"""Strength suite.

The fast tests build a tiny bank and check the plumbing with a tiny network.
The ``strength`` tests measure a real checkpoint against the exact solver and are
skipped unless ``HEARTS_STRENGTH_CKPT`` points at one (they take minutes).
Thresholds come from the Phase 0 baseline of ``ckpt_0039`` and are meant to be
tightened as training improves::

    HEARTS_STRENGTH_CKPT=artifacts/perfect/ckpt_0039.pt pytest -m strength tests/test_strength.py -s
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from hearts.perfect.model import NetConfig, PerfectNet, save_checkpoint
from hearts.perfect.regimes import Regime
from hearts.perfect.strength import (
    VIEWS,
    OracleAgent,
    RandomStrengthAgent,
    StrengthSpec,
    build_bank,
    evaluate_bank,
    load_or_build_bank,
    monotonic_in_search,
    sample_positions,
    summarize_view,
    _evaluate_positions,
)

STRENGTH_CKPT = os.environ.get("HEARTS_STRENGTH_CKPT")
strength = pytest.mark.skipif(not STRENGTH_CKPT, reason="set HEARTS_STRENGTH_CKPT to run the strength suite")


@pytest.fixture(scope="module")
def tiny_bank():
    return build_bank(3, 6, seed=5)


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory) -> Path:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("ckpt") / "tiny.pt"
    save_checkpoint(path, PerfectNet(NetConfig(d_model=32, n_blocks=1)), {"iteration": 0})
    return path


def test_sample_positions_are_seeded_and_playable() -> None:
    a = sample_positions(4, 5, seed=1)
    b = sample_positions(4, 5, seed=1)
    assert [s.hash_full() for s in a] == [s.hash_full() for s in b]
    assert all(s.max_hand == 4 and len(s.legal_moves()) >= 2 for s in a)
    offsets = {s.cards_left % 4 for s in sample_positions(4, 24, seed=2)}
    assert offsets == {0, 1, 2, 3}  # trick boundary and every mid-trick position


def test_bank_views_and_oracle_regret_zero(tiny_bank) -> None:
    assert len(tiny_bank.positions) == 6 * len(VIEWS)
    for pos in tiny_bank.positions:
        assert set(pos.cost) == set(pos.state.legal_moves())
        assert pos.optimal and all(pos.regret(c) == 0 for c in pos.optimal)
        assert pos.regime.describe(pos.acting).startswith(pos.view.replace("defend", "versus").replace("attack", "versus"))
        if pos.view == "attack":
            assert pos.regime.is_versus and pos.regime_target != pos.acting
        if pos.view == "defend":
            assert pos.regime_target == pos.acting
    regrets, errs, _, _ = _evaluate_positions(OracleAgent(), tiny_bank.positions)
    assert regrets and max(regrets) == 0 and max(errs) == 0


def test_random_agent_has_positive_regret(tiny_bank) -> None:
    regrets, _, secs, _ = _evaluate_positions(RandomStrengthAgent(seed=1), tiny_bank.positions)
    m = summarize_view("k3", "all", "random", regrets, [], secs)
    assert m is not None and 0 <= m.optimal_rate <= 1 and m.mean_regret >= 0
    assert m.n == len(tiny_bank.positions)


def test_evaluate_bank_with_tiny_net_both_searches(tiny_bank, tiny_ckpt: Path) -> None:
    policy = evaluate_bank(StrengthSpec("policy", str(tiny_ckpt)), tiny_bank)
    assert {m.view for m in policy} == set(VIEWS)
    assert all(m.value_mae is not None for m in policy)
    searched = evaluate_bank(StrengthSpec("mcts", str(tiny_ckpt), 8), tiny_bank)
    assert {m.view for m in searched} == set(VIEWS)
    # Parallel path gives the same regrets as the serial path.
    par = evaluate_bank(StrengthSpec("policy", str(tiny_ckpt)), tiny_bank, workers=2, chunk=4)
    for a, b in zip(sorted(policy, key=lambda m: m.view), sorted(par, key=lambda m: m.view)):
        assert np.allclose(sorted(a.regrets), sorted(b.regrets))


def test_bank_cache_round_trip(tmp_path: Path) -> None:
    b1 = load_or_build_bank(3, 3, 9, directory=tmp_path)
    b2 = load_or_build_bank(3, 3, 9, directory=tmp_path)
    assert [p.state for p in b1.positions] == [p.state for p in b2.positions]
    assert [p.cost for p in b1.positions] == [p.cost for p in b2.positions]


def test_arena_versus_attackers(tiny_ckpt: Path) -> None:
    """Three malicious copies (regime=attack) against one paranoid defender; the match must run and score."""
    from hearts.perfect.arena import AgentSpec, run_match

    me = AgentSpec(kind="mcts", checkpoint=str(tiny_ckpt), sims=4, regime="paranoid")
    them = AgentSpec(kind="mcts", checkpoint=str(tiny_ckpt), sims=4, regime="attack")
    assert "paranoid" in me.label and "attack" in them.label
    stats = run_match(me, them, 4, seats_a_per_game=1, base_seed=5, workers=1)
    assert stats.n_games == 4 and all(sum(o.scores) in (26, 78) for o in stats.outcomes)


def test_monotonic_check_parses_labels() -> None:
    from hearts.perfect.strength import ViewMetrics

    def m(agent: str, regret: float) -> ViewMetrics:
        return ViewMetrics("k4", "defend", agent, 10, 0.5, regret, 1, 0, None, 0.0)

    ok = [m("mcts50[x]", 0.5), m("mcts200[x]", 0.3), m("mcts800[x]", 0.3)]
    assert monotonic_in_search(ok) == []
    bad = [m("mcts50[x]", 0.2), m("mcts200[x]", 0.4)]
    assert len(monotonic_in_search(bad)) == 1


# --------------------------------------------------------------------- real checkpoint
# Measured on ckpt_0039 (bank seed 2026, n=400 per bank, 200 simulations), see
# artifacts/perfect/strength/*.json and the README's "How strong it is" section:
#
#   legacy PUCT search            k4 defend regret 0.630 / opt 82.5%   k7 defend 1.300 / 76.5%
#   Gumbel search, solver off     k4 defend regret 0.453 / opt 87.2%   k4 attack 0.448 / 88.0%
#   Gumbel search, solver on      k4..k6 defend/attack exact (0.000)   k7 defend 0.242 / 92.8%, attack 0.107 / 96.0%
#
# ``THRESHOLDS_PLAY`` is what the bot actually plays (solver on): the solved banks must stay exact
# and the 28-card bank must not fall below the ckpt_0039 numbers. ``THRESHOLDS_NET`` turns the
# solver off and bounds the network-guided search alone; tighten both as training improves.
THRESHOLDS_PLAY = {
    ("k4", "defend"): dict(mean_regret=0.0, optimal_rate=1.0),
    ("k4", "attack"): dict(mean_regret=0.0, optimal_rate=1.0),
    ("k5", "defend"): dict(mean_regret=0.0, optimal_rate=1.0),
    ("k7", "defend"): dict(mean_regret=0.30, optimal_rate=0.90),
    ("k7", "attack"): dict(mean_regret=0.15, optimal_rate=0.94),
    ("k7", "self_interest"): dict(mean_regret=1.25, optimal_rate=0.70),
}
THRESHOLDS_NET = {
    ("k4", "defend"): dict(mean_regret=0.55, optimal_rate=0.84),
    ("k4", "attack"): dict(mean_regret=0.55, optimal_rate=0.84),
    ("k4", "self_interest"): dict(mean_regret=0.60, optimal_rate=0.82),
    ("k7", "defend"): dict(mean_regret=1.40, optimal_rate=0.74),
    ("k7", "self_interest"): dict(mean_regret=1.25, optimal_rate=0.72),
}


def _check(metrics, thresholds) -> list[str]:
    failures = []
    for m in metrics:
        print(m.row())
        thr = thresholds.get((m.bank, m.view))
        if thr is None:
            continue
        if m.mean_regret > thr["mean_regret"] + 1e-9 or m.optimal_rate < thr["optimal_rate"] - 1e-9:
            failures.append(m.row())
    return failures


@strength
@pytest.mark.strength
def test_checkpoint_regret_against_oracle() -> None:
    """What the bot plays: Gumbel search with the exact endgame solver inside the tree."""
    from hearts.perfect.strength import default_workers

    sims = int(os.environ.get("HEARTS_STRENGTH_SIMS", "200"))
    n = int(os.environ.get("HEARTS_STRENGTH_N", "400"))
    failures = []
    for k in (4, 5, 7):
        bank = load_or_build_bank(k, n, 2026, workers=default_workers())
        failures += _check(evaluate_bank(StrengthSpec("mcts", STRENGTH_CKPT, sims), bank, workers=default_workers()), THRESHOLDS_PLAY)
    assert not failures, "\n".join(failures)


@strength
@pytest.mark.strength
def test_checkpoint_network_regret_without_solver() -> None:
    """The network-guided search alone, solver off, so the banks inside solver range measure the net."""
    from hearts.perfect.strength import default_workers

    search = os.environ.get("HEARTS_STRENGTH_SEARCH", "mcts")
    sims = int(os.environ.get("HEARTS_STRENGTH_SIMS", "200"))
    n = int(os.environ.get("HEARTS_STRENGTH_N", "400"))
    options = (("solver", 0),) if search == "mcts" else ()
    failures = []
    for k in (4, 7):
        bank = load_or_build_bank(k, n, 2026, workers=default_workers())
        failures += _check(evaluate_bank(StrengthSpec(search, STRENGTH_CKPT, sims, options), bank, workers=default_workers()), THRESHOLDS_NET)
    assert not failures, "\n".join(failures)


@strength
@pytest.mark.strength
def test_checkpoint_search_is_monotonic() -> None:
    from hearts.perfect.strength import default_workers

    search = os.environ.get("HEARTS_STRENGTH_SEARCH", "mcts")
    n = int(os.environ.get("HEARTS_STRENGTH_N", "200"))
    options = (("solver", 0),) if search == "mcts" else ()  # solved banks are flat at zero with the solver on
    bank = load_or_build_bank(5, n, 2026, workers=default_workers())
    metrics = []
    for sims in (50, 200, 800):
        metrics.extend(evaluate_bank(StrengthSpec(search, STRENGTH_CKPT, sims, options), bank, workers=default_workers()))
    for m in metrics:
        print(m.row())
    # Allow a small amount of noise; more search must not make play clearly worse.
    assert monotonic_in_search(metrics, tolerance=0.05) == []
