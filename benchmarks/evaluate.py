"""Score a perfect-information network on the solved spots.

One forward pass per spot. Tree search is not part of the score: with the true
terminal totals these hands are small enough that search finds the card without
having learned anything. The number that moves as a checkpoint improves is
whether the policy already ranks a perfect card first, and how far the value
head is from that round total.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from benchmarks.positions import POSITIONS, BenchmarkPosition, label
from hearts.perfect.encode import (
    POINTS_PER_ROUND,
    encode_perfect,
    legal_mask_for,
    normalize_scores,
    rotate_to_relative,
)
from hearts.perfect.game import card_from_id
from hearts.perfect.model import PerfectNet, predict


def points_from_value(z: float) -> float:
    """Inverse of ``normalize_points``. ``1`` is 0 points and ``-1`` is 26."""
    return (1.0 - float(z)) * (POINTS_PER_ROUND / 2.0)


@dataclass(frozen=True)
class PositionScore:
    name: str
    skill: str
    optimal: tuple[str, ...]
    chosen: str
    correct: bool
    optimal_prior: float
    true_hero_points: int
    predicted_hero_points: float
    hero_abs_error: float
    value_abs_error: float


@dataclass(frozen=True)
class BenchmarkReport:
    positions: tuple[PositionScore, ...]

    @property
    def n(self) -> int:
        return len(self.positions)

    @property
    def n_correct(self) -> int:
        return sum(1 for row in self.positions if row.correct)

    @property
    def policy_accuracy(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    @property
    def mean_optimal_prior(self) -> float:
        if not self.positions:
            return 0.0
        return float(np.mean([row.optimal_prior for row in self.positions]))

    @property
    def mean_hero_abs_error(self) -> float:
        if not self.positions:
            return 0.0
        return float(np.mean([row.hero_abs_error for row in self.positions]))

    @property
    def mean_value_abs_error(self) -> float:
        if not self.positions:
            return 0.0
        return float(np.mean([row.value_abs_error for row in self.positions]))

    def format(self) -> str:
        lines = [
            f"{'spot':<22} {'skill':<20} {'card':<4} {'hit':<4} {'prior':>6} {'pred':>7} {'true':>5} {'err':>6}",
        ]
        for row in self.positions:
            mark = "ok" if row.correct else "miss"
            lines.append(
                f"{row.name:<22} {row.skill:<20} {row.chosen:<4} {mark:<4} {row.optimal_prior:6.2f} "
                f"{row.predicted_hero_points:7.2f} {row.true_hero_points:5d} {row.hero_abs_error:6.2f}"
            )
        lines.append(
            f"policy {self.n_correct}/{self.n}    "
            f"mean prior on a perfect card {self.mean_optimal_prior:.2f}    "
            f"hero value MAE {self.mean_hero_abs_error:.2f} points    "
            f"four-seat value MAE {self.mean_value_abs_error:.2f} points"
        )
        return "\n".join(lines)


def _score_one(net: PerfectNet, pos: BenchmarkPosition) -> PositionScore:
    hero = pos.hero
    obs = encode_perfect(pos.state, hero)
    mask = legal_mask_for(pos.state, hero)
    priors, values = predict(net, [obs], [mask])
    prior = priors[0]
    chosen_id = int(np.argmax(prior))
    optimal_ids = {item.card_id for item in pos.optimal_cards}
    true_rel = rotate_to_relative(normalize_scores(pos.scores), hero)
    predicted = values[0]
    hero_pred = points_from_value(predicted[0])
    seat_err = [
        abs(points_from_value(predicted[seat]) - points_from_value(true_rel[seat]))
        for seat in range(4)
    ]
    return PositionScore(
        name=pos.name,
        skill=pos.skill,
        optimal=tuple(label(item) for item in pos.optimal_cards),
        chosen=label(card_from_id(chosen_id)),
        correct=chosen_id in optimal_ids,
        optimal_prior=float(sum(prior[card_id] for card_id in optimal_ids)),
        true_hero_points=pos.hero_points,
        predicted_hero_points=hero_pred,
        hero_abs_error=abs(hero_pred - pos.hero_points),
        value_abs_error=float(np.mean(seat_err)),
    )


@torch.inference_mode()
def evaluate_net(net: PerfectNet, positions: tuple[BenchmarkPosition, ...] = POSITIONS) -> BenchmarkReport:
    """Greedy policy and value error on each spot. ``net`` is set to eval."""
    was_training = net.training
    net.eval()
    try:
        rows = tuple(_score_one(net, pos) for pos in positions)
    finally:
        net.train(was_training)
    return BenchmarkReport(rows)
