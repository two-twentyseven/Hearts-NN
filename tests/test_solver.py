from __future__ import annotations

import numpy as np
import pytest

from hearts.cards import Card, Rank, Suit
from hearts.perfect import fast
from hearts.perfect.fast import FastState, from_game_state
from hearts.perfect.encode import relative_round_points
from hearts.perfect.solver import REGIME_SELF_INTEREST, REGIME_VERSUS, solve, solve_moves, solve_z
from test_fast_engine import _endgame


def c(rank: Rank, suit: Suit) -> Card:
    return Card(rank, suit)


# --------------------------------------------------------------------- brute force
def _brute_versus(state: FastState, target: int) -> int:
    if state.is_over:
        return state.final_scores()[target]
    vals = [_brute_versus(state.play(m), target) for m in state.legal_moves()]
    return min(vals) if state.to_move == target else max(vals)


def _maxn_key(v: list[int], p: int, _r: int) -> tuple:
    rel = 4 * v[p] - sum(v)
    return (rel, -sum(v), tuple(v))


def _brute_maxn(state: FastState, root: int) -> list[int]:
    if state.is_over:
        return state.final_scores()
    p = state.to_move
    best = None
    for m in state.legal_moves():
        v = _brute_maxn(state.play(m), root)
        if best is None or _maxn_key(v, p, root) < _maxn_key(best, p, root):
            best = v
    return best


def _small_positions(n: int, cards_left: int, seed0: int = 0) -> list[FastState]:
    out = []
    s = seed0
    while len(out) < n:
        fs = fast.random_playout(fast.new_hold_round_fast(seed=s), s, cards_left)
        s += 1
        if fs.is_over or len(fs.legal_moves()) < 2:
            continue
        out.append(fs)
    return out


@pytest.mark.parametrize("cards_left", [8, 11, 12])
def test_versus_matches_brute_force(cards_left: int) -> None:
    for fs in _small_positions(12, cards_left, seed0=100 * cards_left):
        for target in range(4):
            res = solve(fs, REGIME_VERSUS, target)
            assert res.complete
            assert res.points[target] == _brute_versus(fs, target)
            assert np.isnan(res.points[(target + 1) % 4])


@pytest.mark.parametrize("cards_left", [8, 11, 12])
def test_maxn_matches_brute_force(cards_left: int) -> None:
    for fs in _small_positions(12, cards_left, seed0=7 + 100 * cards_left):
        for root in range(4):
            res = solve(fs, REGIME_SELF_INTEREST, root)
            assert res.complete
            assert res.points.tolist() == _brute_maxn(fs, root)


def test_solve_moves_regret_and_optimal_sets() -> None:
    for fs in _small_positions(8, 10, seed0=900):
        acting = fs.to_move
        # self interest: cost is own points minus the table mean
        mv = solve_moves(fs, REGIME_SELF_INTEREST)
        assert set(mv.cost) == set(fs.legal_moves())
        for card, v in mv.points.items():
            assert v.tolist() == _brute_maxn(fs.play(card), acting)
            assert mv.cost[card] == pytest.approx(relative_round_points(v)[acting])
        assert mv.optimal and all(mv.regret(a) == 0 for a in mv.optimal)
        solved = solve(fs, REGIME_SELF_INTEREST).points
        assert min(mv.cost.values()) == pytest.approx(relative_round_points(solved)[acting])
        # versus with the actor as target: cost = target points
        mv_t = solve_moves(fs, REGIME_VERSUS, acting)
        assert min(mv_t.cost.values()) == solve(fs, REGIME_VERSUS, acting).points[acting]
        # versus with another target: actor maximizes the target's points
        tgt = (acting + 1) % 4
        mv_a = solve_moves(fs, REGIME_VERSUS, tgt)
        assert -min(mv_a.cost.values()) == solve(fs, REGIME_VERSUS, tgt).points[tgt]
        assert all(mv_a.regret(a) >= 0 for a in mv_a.cost)


def test_known_endgame() -> None:
    fs = from_game_state(_endgame())
    base = fs.round_points()[0]
    ah, two_c = c(Rank.ACE, Suit.HEARTS).card_id, c(Rank.TWO, Suit.CLUBS).card_id
    # Paranoid (versus seat 0): AH lead costs 4, 2C lead costs 16 because seat 1 keeps the queen.
    mv = solve_moves(fs, REGIME_VERSUS, 0)
    assert mv.cost[ah] == base + 4 and mv.cost[two_c] == base + 16
    assert mv.optimal == {ah}
    # Self-interest: no targeting. Seat 1 is indifferent in own points on a 2C lead;
    # the lex tie-break dumps QS, so both of seat 0's leads cost the same (no moon).
    mv2 = solve_moves(fs, REGIME_SELF_INTEREST, 0)
    mean = 6.5
    assert mv2.cost[ah] == pytest.approx((base + 4) - mean)
    assert mv2.cost[two_c] == pytest.approx((base + 4) - mean)
    mv3 = solve_moves(fs, REGIME_SELF_INTEREST, 2)
    assert mv3.cost[two_c] == pytest.approx((base + 4) - mean)


def test_node_limit_reports_incomplete() -> None:
    fs = fast.new_hold_round_fast(seed=11)
    fs = fs.play(fs.legal_moves()[0])
    res = solve(fs, REGIME_SELF_INTEREST, node_limit=1000)
    assert not res.complete
    assert solve_z(fs, REGIME_SELF_INTEREST, 0, node_limit=1000) is None


def test_solve_z_fills_versus_and_is_normalized() -> None:
    fs = _small_positions(1, 8, seed0=5)[0]
    z = solve_z(fs, REGIME_VERSUS, fs.to_move)
    assert z is not None and z.shape == (4,) and np.all(np.abs(z) <= 1.0)
    res = solve(fs, REGIME_VERSUS, fs.to_move)
    assert np.isclose(z[fs.to_move], 1.0 - 2.0 * res.points[fs.to_move] / 26.0)


def test_solver_is_deterministic_and_terminal() -> None:
    fs = _small_positions(1, 9, seed0=42)[0]
    a = solve(fs, REGIME_SELF_INTEREST, 1)
    b = solve(fs, REGIME_SELF_INTEREST, 1)
    assert a.points.tolist() == b.points.tolist()
    finished = fast.random_playout(fs, 3, 0)
    assert finished.is_over
    r = solve(finished, REGIME_SELF_INTEREST, 0)
    assert r.points.tolist() == finished.final_scores() and r.nodes == 0
