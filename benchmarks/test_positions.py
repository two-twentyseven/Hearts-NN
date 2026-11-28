"""The solved spots are the ground truth a later network is scored against.

Search is checked here too, with an untrained net: a few hundred paranoid
simulations reach the real totals and have to find the same card.
The network itself is scored by ``evaluate_net``, which does not search.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from benchmarks.evaluate import evaluate_net
from benchmarks.positions import POSITIONS, card
from benchmarks.solve import choose_card, play_out, solve
from hearts.perfect.encode import encode_perfect, normalize_points
from hearts.perfect.fast import from_game_state
from hearts.perfect.model import NetConfig, PerfectNet
from hearts.perfect.regimes import Regime
from hearts.perfect.search import SearchConfig, Searcher
from hearts.rules import score_captured_cards


def test_catalog_covers_distinct_spots() -> None:
    names = [pos.name for pos in POSITIONS]
    assert len(names) == len(set(names)) == 8
    skills = {pos.skill for pos in POSITIONS}
    assert len(skills) == len(POSITIONS)


@pytest.mark.parametrize("pos", POSITIONS, ids=[pos.name for pos in POSITIONS])
def test_spot_matches_perfect_play(pos) -> None:
    state = pos.state
    hero = pos.hero
    assert state.current_player == hero
    assert state.trick_number > 1
    encode_perfect(state, hero)  # full deck, every card located
    assert score_captured_cards(state.tricks_won[hero], state.config) == 0

    legal = set(state.legal_moves_for(hero))
    assert pos.trap in legal
    assert set(pos.optimal_cards) <= legal
    assert pos.trap not in pos.optimal_cards

    solved = solve(state)
    assert solved.hero_points == pos.hero_points
    assert set(solved.optimal_cards) == set(pos.optimal_cards)
    assert solved.scores == pos.scores
    assert sum(solved.scores) == 26
    _, replayed = play_out(state, hero)
    assert replayed == pos.scores

    for played, points in solved.by_card:
        if played in pos.optimal_cards:
            assert points == pos.hero_points
        else:
            assert points > pos.hero_points
    trap_points = dict(solved.by_card)[pos.trap]
    assert trap_points == pos.trap_points
    _, trap_scores = play_out(state.play_card(hero, pos.trap), hero)
    assert trap_scores[hero] == pos.trap_points
    assert sum(trap_scores) == (78 if pos.trap_points == 26 else 26)


def test_winning_the_heart_still_has_a_losing_continuation() -> None:
    """The ace is the right card, and the club is the only safe card after it.

    Leading the king on the next trick catches the queen. The puzzle is the
    whole line, not the first trick.
    """
    spot = next(pos for pos in POSITIONS if pos.name == "win_the_heart")
    state = spot.state.play_card(spot.hero, card("AH"))
    solved = solve(state)
    assert solved.hero_points == 4
    assert solved.optimal_cards == (card("2C"),)
    assert dict(solved.by_card)[card("KS")] > 4


def test_duck_then_the_ace_has_to_be_thrown() -> None:
    """After the low club, East leads a diamond. The ace must go on it.

    Keeping the ace and throwing the king leaves the king on the heart, and
    West's queen comes with it.
    """
    spot = next(pos for pos in POSITIONS if pos.name == "the_lead_is_poison")
    state = spot.state.play_card(spot.hero, card("2C"))
    while state.current_player != spot.hero:
        state = state.play_card(state.current_player, choose_card(state, spot.hero))
    solved = solve(state)
    assert solved.hero_points == 0
    assert solved.optimal_cards == (card("AH"),)
    assert dict(solved.by_card)[card("KC")] > 0


def test_moon_seat_dumps_the_queen_rather_than_a_lower_card() -> None:
    """On the heart, the queen gives the hero 14 and the ace of clubs gives 1.

    Both cost West nothing, and the ace has the lower card id. West plays the
    queen, which is the play that maximizes the hero's points.
    """
    spot = next(pos for pos in POSITIONS if pos.name == "stop_the_moon")
    plays, scores = play_out(spot.state.play_card(spot.hero, card("2H")), spot.hero)
    assert plays[0] == (1, card("QS"))
    assert scores == (14, 12, 0, 0)
    assert card("AC").card_id < card("QS").card_id


def _net(seed: int) -> PerfectNet:
    torch.manual_seed(seed)
    return PerfectNet(NetConfig(d_model=32, n_blocks=1)).eval()


def test_untrained_net_report_is_well_formed() -> None:
    report = evaluate_net(_net(0))
    assert report.n == len(POSITIONS)
    assert 0.0 <= report.policy_accuracy <= 1.0
    assert all(np.isfinite(row.predicted_hero_points) for row in report.positions)
    assert all(0.0 <= row.optimal_prior <= 1.0 for row in report.positions)
    text = report.format()
    assert f"policy {report.n_correct}/{report.n}" in text


@pytest.mark.parametrize("pos", POSITIONS, ids=[pos.name for pos in POSITIONS])
@pytest.mark.parametrize("seed", [0, 1])
def test_paranoid_search_finds_the_same_card(pos, seed: int) -> None:
    cfg = SearchConfig(n_simulations=400, dirichlet_eps=0.0)
    searcher = Searcher(_net(seed), cfg, seed=seed)
    result = searcher.search(
        from_game_state(pos.state),
        Regime.versus(pos.hero),
        add_noise=False,
    )
    chosen = int(result.chosen)
    optimal = {item.card_id for item in pos.optimal_cards}
    assert chosen in optimal
    assert result.visit_counts[chosen] > result.visit_counts[pos.trap.card_id]
    if np.isfinite(result.q_values[chosen]):
        # Endgame solver / terminal leaf: value matches the known hero points.
        assert np.isclose(result.q_values[chosen], normalize_points(pos.hero_points), atol=0.15)
