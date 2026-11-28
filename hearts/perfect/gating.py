"""Promotion gate for new checkpoints.

A candidate replaces the current best only if

1. its oracle regret on the small exact banks (``k`` cards per hand, all three views) does not get
   worse than the best's by more than ``regret_tolerance`` points, and
2. an arena match against the best is not lost at 95% confidence. The match is played in chunks and
   stops early once the confidence interval on the per-game gap excludes zero (SPRT-style).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from hearts.perfect.arena import AgentSpec, run_match
from hearts.perfect.strength import DEFAULT_ORACLE_DIR, StrengthSpec, evaluate_bank, load_or_build_bank

GATE_VIEWS = ("self_interest", "defend", "attack")


@dataclass(frozen=True)
class GateConfig:
    oracle_banks: tuple[int, ...] = (4, 5)  # cards per hand of the exact banks used
    oracle_n: int = 200  # positions per bank
    oracle_seed: int = 9090  # different seed from the reporting banks
    oracle_sims: int = 100
    regret_tolerance: float = 0.02  # points of mean regret the candidate may be worse by
    arena_games: int = 120  # maximum games vs best
    arena_chunk: int = 40
    arena_sims: int = 100
    seats_per_game: int = 2
    workers: int = 1
    oracle_dir: str = str(DEFAULT_ORACLE_DIR)


@dataclass
class GateResult:
    passed: bool
    reason: str
    candidate_regret: float | None = None
    best_regret: float | None = None
    arena_games: int = 0
    arena_diff: float | None = None  # best points - candidate points (positive = candidate better)
    arena_ci95: float | None = None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def oracle_regret(checkpoint: Path | str, cfg: GateConfig) -> tuple[float, dict]:
    """Mean regret (points) averaged over banks and views for the ``mcts`` agent at ``oracle_sims``.

    The in-tree solver is disabled here: the gate banks are inside solver range, so with it on every
    network would score zero. This measures the network-guided search alone against ground truth.
    """
    spec = StrengthSpec(kind="mcts", checkpoint=str(checkpoint), sims=cfg.oracle_sims, options=(("solver", 0),))
    per_view: dict[str, float] = {}
    regrets: list[float] = []
    for k in cfg.oracle_banks:
        bank = load_or_build_bank(k, cfg.oracle_n, cfg.oracle_seed, directory=cfg.oracle_dir, workers=cfg.workers)
        for m in evaluate_bank(spec, bank, views=GATE_VIEWS, workers=cfg.workers):
            per_view[f"k{k}/{m.view}"] = m.mean_regret
            regrets.extend(m.regrets)
    return float(np.mean(regrets)) if regrets else float("nan"), per_view


def arena_gate(candidate: Path | str, best: Path | str, cfg: GateConfig, *, base_seed: int) -> tuple[bool | None, int, float, float]:
    """Play candidate vs best in chunks; returns ``(verdict, games, diff, ci95)``.

    ``verdict`` is True when the candidate is better at 95% confidence, False when worse, None when
    the maximum number of games was reached without separation (counts as a pass).
    """
    a = AgentSpec(kind="mcts", checkpoint=str(candidate), sims=cfg.arena_sims)
    b = AgentSpec(kind="mcts", checkpoint=str(best), sims=cfg.arena_sims)
    gaps: list[float] = []
    played = 0
    while played < cfg.arena_games:
        n = min(cfg.arena_chunk, cfg.arena_games - played)
        stats = run_match(a, b, n, seats_a_per_game=cfg.seats_per_game, base_seed=base_seed + played, workers=cfg.workers)
        for o in stats.outcomes:
            seats_a = set(o.seats_a)
            pa = np.mean([o.scores[s] for s in seats_a])
            pb = np.mean([o.scores[s] for s in range(4) if s not in seats_a])
            gaps.append(float(pb - pa))
        played += n
        diff = float(np.mean(gaps))
        ci = 1.96 * float(np.std(gaps, ddof=1)) / np.sqrt(len(gaps)) if len(gaps) > 1 else float("inf")
        if diff - ci > 0:
            return True, played, diff, ci
        if diff + ci < 0:
            return False, played, diff, ci
    return None, played, diff, ci


def gate(candidate: Path | str, best: Path | str, cfg: GateConfig, *, base_seed: int, best_regret: float | None = None) -> GateResult:
    cand_regret, cand_detail = oracle_regret(candidate, cfg)
    if best_regret is None:
        best_regret, _ = oracle_regret(best, cfg)
    details = {"candidate_regret_by_view": cand_detail}
    if cand_regret > best_regret + cfg.regret_tolerance:
        return GateResult(False, f"oracle regret worsened {best_regret:.3f} -> {cand_regret:.3f}", cand_regret, best_regret, details=details)
    if cfg.arena_games <= 0:
        return GateResult(True, "oracle regret ok (arena disabled)", cand_regret, best_regret, details=details)
    verdict, games, diff, ci = arena_gate(candidate, best, cfg, base_seed=base_seed)
    if verdict is False:
        return GateResult(False, f"arena: candidate worse ({diff:+.2f} +/- {ci:.2f} over {games} games)", cand_regret, best_regret, games, diff, ci, details)
    how = "better" if verdict else "not separable"
    return GateResult(True, f"arena: candidate {how} ({diff:+.2f} +/- {ci:.2f} over {games} games)", cand_regret, best_regret, games, diff, ci, details)


__all__ = ["GATE_VIEWS", "GateConfig", "GateResult", "arena_gate", "gate", "oracle_regret"]
