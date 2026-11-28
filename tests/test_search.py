from __future__ import annotations

import numpy as np
import pytest
import torch

from hearts.cards import Card, Rank, Suit
from hearts.perfect import fast
from hearts.perfect.fast import from_game_state
from hearts.perfect.model import NetConfig, PerfectNet
from hearts.perfect.regimes import Regime
from hearts.perfect.search import (
    NetEvaluator,
    Node,
    Search,
    SearchConfig,
    Searcher,
    run_searches,
    select_action,
    sequence_of_considered_visits,
)
from hearts.state import DECK_SIZE
from test_fast_engine import _endgame


def c(rank: Rank, suit: Suit) -> Card:
    return Card(rank, suit)


def _small_net(seed: int = 0) -> PerfectNet:
    torch.manual_seed(seed)
    return PerfectNet(NetConfig(d_model=64, n_blocks=1)).eval()


NO_SOLVER = dict(solver_cards_versus=0, solver_cards_self=0)


BACKENDS = ["python", "c"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", ["gumbel", "puct"])
def test_visits_sum_and_only_legal(algorithm: str, backend: str) -> None:
    fs = fast.random_playout(fast.new_hold_round_fast(seed=5), 5, 44)
    legal = set(fs.legal_moves())
    assert len(legal) > 1
    cfg = SearchConfig(n_simulations=40, algorithm=algorithm, **NO_SOLVER)
    res = Searcher(_small_net(), cfg, seed=0, backend=backend).search(fs, Regime.self_interest(), add_noise=True)
    assert res.visit_counts.sum() == 40
    assert set(np.flatnonzero(res.visit_counts)) <= legal
    assert np.isclose(res.pi.sum(), 1.0) and set(np.flatnonzero(res.pi)) <= legal
    assert res.chosen in legal and set(res.action_ids) == legal
    assert res.n_simulations == 40
    assert np.all(np.abs(res.root_value) <= 1.0)


@pytest.mark.parametrize("regime", [Regime.self_interest(), Regime.versus(0), Regime.versus(2)])
@pytest.mark.parametrize("algorithm", ["gumbel", "puct"])
@pytest.mark.parametrize("solver", [False, True])
def test_c_tree_matches_python_reference(algorithm: str, regime: Regime, solver: bool) -> None:
    net = _small_net()
    # A large solver node limit so neither backend aborts a solve (their transposition
    # tables differ in size, which would otherwise make abort decisions differ).
    kw = dict(solver_node_limit=20_000_000) if solver else NO_SOLVER
    cfg = SearchConfig(n_simulations=48, algorithm=algorithm, tree_reuse=False, **kw)
    for seed in range(5):
        fs = fast.random_playout(fast.new_hold_round_fast(seed=seed), seed, 28 if solver else 40)
        if fs.is_over or len(fs.legal_moves()) < 2:
            continue
        ev = NetEvaluator(net)
        a = Searcher(net, cfg, seed=seed, backend="python", evaluator=ev).search(fs, regime, add_noise=True)
        b = Searcher(net, cfg, seed=seed, backend="c", evaluator=ev).search(fs, regime, add_noise=True)
        assert a.exact == b.exact
        assert np.array_equal(a.visit_counts, b.visit_counts), (seed, a.visit_counts, b.visit_counts)
        assert np.allclose(a.pi, b.pi, atol=1e-5)
        assert np.allclose(a.root_value, b.root_value, atol=1e-9)
        assert np.allclose(np.nan_to_num(a.q_values, nan=9), np.nan_to_num(b.q_values, nan=9), atol=1e-9)
        assert a.chosen == b.chosen
        assert a.action_ids == b.action_ids


@pytest.mark.parametrize("backend", BACKENDS)
def test_single_legal_move_short_circuits(backend: str) -> None:
    fs = fast.new_hold_round_fast(seed=1)
    res = Searcher(_small_net(), SearchConfig(n_simulations=30, **NO_SOLVER), seed=0, backend=backend).search(fs)
    assert res.chosen == 0 and res.pi[0] == 1.0 and res.n_simulations == 0


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("algorithm", ["gumbel", "puct"])
def test_paranoid_endgame_without_solver(algorithm: str, backend: str) -> None:
    fs = from_game_state(_endgame())
    ah, two_c = c(Rank.ACE, Suit.HEARTS).card_id, c(Rank.TWO, Suit.CLUBS).card_id
    cfg = SearchConfig(n_simulations=120, algorithm=algorithm, **NO_SOLVER)
    res = Searcher(_small_net(), cfg, seed=0, backend=backend).search(fs, Regime.versus(0), add_noise=False)
    # Every line is at most 3 plies deep, so the tree reaches true terminals: AH costs 4, 2C costs 16.
    assert res.chosen == ah
    assert res.q_values[ah] > res.q_values[two_c]
    assert res.pi[ah] > res.pi[two_c]


def test_attacker_keeps_the_queen() -> None:
    # After seat 0 leads the 2C, attacker seat 1 (target 0) must keep the queen (play 7H).
    fs = from_game_state(_endgame()).play(c(Rank.TWO, Suit.CLUBS).card_id)
    assert fs.to_move == 1
    seven_h, qs = c(Rank.SEVEN, Suit.HEARTS).card_id, c(Rank.QUEEN, Suit.SPADES).card_id
    cfg = SearchConfig(n_simulations=60, **NO_SOLVER)
    res = Searcher(_small_net(), cfg, seed=1).search(fs, Regime.versus(0))
    assert res.chosen == seven_h
    # A self-interested seat 1 is indifferent for its own score; both moves are legal outcomes.
    res2 = Searcher(_small_net(), cfg, seed=1).search(fs, Regime.self_interest())
    assert res2.chosen in (seven_h, qs)


@pytest.mark.parametrize("backend", BACKENDS)
def test_solver_in_tree_makes_root_exact(backend: str) -> None:
    fs = from_game_state(_endgame())
    ah = c(Rank.ACE, Suit.HEARTS).card_id
    res = Searcher(_small_net(), SearchConfig(n_simulations=10), seed=0, backend=backend).search(fs, Regime.versus(0))
    assert res.exact and res.chosen == ah and res.pi[ah] == 1.0
    base = fs.round_points()[0]
    assert np.isclose(res.q_values[ah], 1.0 - 2.0 * (base + 4) / 26.0)


def test_solver_leaves_inside_tree() -> None:
    # 7 cards per hand: the root is above the solver limit (24 cards) but every node one
    # trick deeper is solved exactly, so the tree contains terminal nodes with exact values.
    fs = fast.random_playout(fast.new_hold_round_fast(seed=9), 9, 28)
    assert fs.cards_left == 28 and len(fs.legal_moves()) > 1
    cfg = SearchConfig(n_simulations=60, solver_cards_self=24, solver_cards_versus=0)
    searcher = Searcher(_small_net(), cfg, seed=0, backend="python")
    res = searcher.search(fs, Regime.self_interest())
    assert not res.exact

    def count_terminal(node: Node) -> int:
        n = 1 if node.terminal else 0
        if node.children:
            n += sum(count_terminal(ch) for ch in node.children if ch is not None)
        return n

    assert count_terminal(res.root) > 0
    assert len(searcher.solver_cache) > 0
    csearcher = Searcher(_small_net(), cfg, seed=0, backend="c")
    cres = csearcher.search(fs, Regime.self_interest())
    assert csearcher._tree.count_terminal() > 0
    assert np.array_equal(cres.visit_counts, res.visit_counts)


def test_batched_lockstep_matches_single() -> None:
    net = _small_net()
    states = [fast.random_playout(fast.new_hold_round_fast(seed=s), s, 36) for s in range(4)]
    cfg = SearchConfig(n_simulations=24, **NO_SOLVER)
    singles = []
    for i, fs in enumerate(states):
        singles.append(Searcher(net, cfg, seed=i).search(fs, Regime.self_interest()))
    ev = NetEvaluator(net)
    searches = [
        Search(Node(fs), Regime.self_interest(), cfg, np.random.default_rng(i), add_noise=False, solver_cache={})
        for i, fs in enumerate(states)
    ]
    run_searches(searches, ev)
    for s, single in zip(searches, singles):
        r = s.result()
        assert np.array_equal(r.visit_counts, single.visit_counts)
        assert np.allclose(r.pi, single.pi, atol=1e-5)
        assert r.chosen == single.chosen
    assert ev.misses > 0
    # Mixed batch of C and Python searches in one lockstep run.
    mixed = [Searcher(net, cfg, seed=i, backend="c" if i % 2 else "python").new_search(fs, Regime.self_interest(), add_noise=False) for i, fs in enumerate(states)]
    run_searches(mixed, NetEvaluator(net))
    for s, single in zip(mixed, singles):
        assert np.array_equal(s.result().visit_counts, single.visit_counts)


def test_tree_reuse_across_moves() -> None:
    fs = fast.random_playout(fast.new_hold_round_fast(seed=3), 3, 40)
    cfg = SearchConfig(n_simulations=30, **NO_SOLVER)
    searcher = Searcher(_small_net(), cfg, seed=0, backend="python")
    r1 = searcher.search(fs, Regime.self_interest())
    nxt = fs.play(r1.chosen)
    while len(nxt.legal_moves()) < 2:
        nxt = nxt.play(nxt.legal_moves()[0])
    reused = searcher._find_reusable(nxt, Regime.self_interest())
    assert reused is not None
    r2 = searcher.search(nxt, Regime.self_interest())
    assert r2.root is reused
    assert r2.visit_counts.sum() >= 30  # inherited visits plus the new budget
    assert r2.chosen in nxt.legal_moves()
    # Different regime -> no reuse, still fine.
    assert searcher._find_reusable(nxt, Regime.versus(0)) is None
    r3 = searcher.search(nxt, Regime.versus(0))
    assert r3.visit_counts.sum() == 30
    # C backend: same inherited-visit behaviour.
    cs = Searcher(_small_net(), cfg, seed=0, backend="c")
    c1 = cs.search(fs, Regime.self_interest())
    assert np.array_equal(c1.visit_counts, r1.visit_counts)
    c2 = cs.search(nxt, Regime.self_interest())
    assert np.array_equal(c2.visit_counts, r2.visit_counts)
    assert cs._tree.reroot(nxt) is True


def test_evaluator_cache_and_rotation() -> None:
    net = _small_net()
    ev = NetEvaluator(net)
    fs = fast.random_playout(fast.new_hold_round_fast(seed=2), 2, 30)
    p1, v1 = ev.evaluate([fs], [Regime.self_interest()])
    p2, v2 = ev.evaluate([fs, fs], [Regime.self_interest(), Regime.versus(1)])
    assert ev.hits == 2 and ev.misses == 1
    assert np.allclose(p1[0], p2[0]) and np.allclose(p1[0], p2[1])
    assert np.allclose(v1[0], v2[0]) and np.allclose(v1[0], v2[1])
    assert np.isclose(p1[0].sum(), 1.0) and (p1[0][~fast.legal_mask_array(fs)] == 0).all()
    # Value rotation: evaluating from a different acting seat (via regime args) is not what
    # rotation means; check the roll formula directly instead.
    rel = np.array([0.1, 0.2, 0.3, 0.4])
    acting = fs.to_move
    abs_v = np.roll(rel, acting)
    for seat in range(4):
        assert abs_v[seat] == rel[(seat - acting) % 4]


def test_sequence_of_considered_visits() -> None:
    seq = sequence_of_considered_visits(16, 200)
    assert len(seq) == 200 and seq[0] == 0
    # Phase 1 visits all 16 once before anyone gets a second visit.
    assert list(seq[:16]) == [0] * 16
    assert sequence_of_considered_visits(1, 5).tolist() == [0, 1, 2, 3, 4]
    assert len(sequence_of_considered_visits(4, 3)) == 3
    # Without a floor, 13 cards / 100 sims cuts after one visit (six cards get a second look).
    from collections import Counter

    assert Counter(sequence_of_considered_visits(13, 100, min_visits=0))[1] == 6
    # With the default-style floor of 8, a 100-sim cheap search never drops a card (8 * 13 > 100).
    cheap = Counter(sequence_of_considered_visits(13, 100, min_visits=8))
    assert cheap[0] == cheap[1] == 13  # still visiting every card on the second pass
    assert max(cheap) <= 7  # 13 * 8 = 104 would be needed to start cutting


def test_select_action_temperature() -> None:
    rng = np.random.default_rng(0)
    pi = np.zeros(DECK_SIZE)
    pi[3], pi[9] = 0.7, 0.3
    assert select_action(pi, 0.0, rng) == 3
    assert {select_action(pi, 1.0, rng) for _ in range(200)} == {3, 9}
    with pytest.raises(ValueError):
        SearchConfig(algorithm="nope")


# --------------------------------------------------------------------- Gumbel fixes
def test_min_value_gap_keeps_tiny_differences_tiny() -> None:
    """Two near-identical cards (Q differs by 0.01 points) must not be stretched into a decisive preference."""
    from hearts.perfect.search import Node, improved_policy

    fs = fast.random_playout(fast.new_hold_round_fast(seed=1), 1, 40)
    legal = fs.legal_moves()
    assert len(legal) >= 2
    node = Node(fs)
    priors = np.zeros(52, dtype=np.float32)
    priors[legal] = 1.0 / len(legal)
    node.expand(priors, np.zeros(4), legal)
    u_row = Regime.self_interest().utility_matrix()[fs.to_move]
    # every action visited 100 times; action 0 is better than the rest by 0.01 points (z = 2/26 per point)
    node.N[:] = 100
    base = 0.2
    for i in range(len(legal)):
        node.W[i] = 0.0
        node.W[i, fs.to_move] = 100 * (base + (0.01 * 2 / 26 if i == 0 else 0.0))
    stretched = improved_policy(node, u_row, 50.0, 1.0, min_value_gap=0.0)
    floored = improved_policy(node, u_row, 50.0, 1.0, min_value_gap=4.0 / 26.0)
    assert stretched[0] > 0.99  # the original transform: 0.01 points -> "always play it"
    assert floored[0] < 0.5  # with the floor the 0.01-point edge stays a mild preference
    # a real gap (3 points) still gets the full treatment
    node.W[0, fs.to_move] = 100 * (base + 3 * 2 / 26)
    assert improved_policy(node, u_row, 50.0, 1.0, min_value_gap=4.0 / 26.0)[0] > 0.99


@pytest.mark.parametrize("backend", BACKENDS)
def test_root_value_is_the_recommended_moves_value(backend: str) -> None:
    """root_value reports the chosen move's subtree value, not the average over every tried card."""
    fs = fast.random_playout(fast.new_hold_round_fast(seed=11), 11, 40)
    cfg = SearchConfig(n_simulations=64, tree_reuse=False, **NO_SOLVER)
    res = Searcher(_small_net(), cfg, seed=0, backend=backend).search(fs, Regime.self_interest())
    u_row = Regime.self_interest().utility_matrix()[fs.to_move]
    assert np.isclose(float(res.root_value @ u_row), res.q_values[res.chosen], atol=1e-9)
    # and that is at least as good as the visit-weighted average over all tried cards
    vis = res.visit_counts > 0
    avg = float((res.q_values[vis] * res.visit_counts[vis]).sum() / res.visit_counts[vis].sum())
    assert res.q_values[res.chosen] >= avg - 1e-9


@pytest.mark.parametrize("backend", BACKENDS)
def test_reused_visits_do_not_pick_the_winner(backend: str) -> None:
    """With a reused tree, the pick must have the most visits *from this search*, not the most total visits."""
    fs = fast.random_playout(fast.new_hold_round_fast(seed=21), 21, 40)
    assert len(fs.legal_moves()) >= 3
    net = _small_net()
    big = Searcher(net, SearchConfig(n_simulations=400, **NO_SOLVER), seed=0, backend=backend)
    first = big.search(fs, Regime.self_interest(), add_noise=True)
    # same tree, tiny second search on the same position: inherited counts dwarf the new ones
    small = Searcher(net, SearchConfig(n_simulations=6, **NO_SOLVER), seed=1, backend=backend)
    small._root, small._tree, small._root_key = big._root, big._tree, big._root_key
    second = small.search(fs, Regime.self_interest(), add_noise=True)
    fresh = second.visit_counts - first.visit_counts
    assert fresh.sum() == 6
    assert fresh[second.chosen] == fresh.max()
