from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from hearts.perfect import fast
from hearts.perfect.arena import MCTSAgent, PolicyAgent, RandomAgent, evaluate
from hearts.perfect.corpus import ReplayBuffer, load_shard, save_shard, shard_size
from hearts.perfect.encode import normalize_scores, rotate_to_relative
from hearts.perfect.model import NetConfig, PerfectNet, PerfectNetV2
from hearts.perfect.regimes import Regime
from hearts.perfect.search import SearchConfig
from hearts.perfect.malicious import versus_attackers
from hearts.perfect.search import Searcher
from hearts.perfect.self_play import SelfPlayConfig, TableSpec, draw_table, generate_games, play_games, with_malicious_attackers
from hearts.perfect.train import EMA, TrainConfig, cosine_lr, points_to_bins, policy_value_loss, train_on_buffer
from hearts.state import DECK_SIZE


def _net() -> PerfectNet:
    return PerfectNet(NetConfig(d_model=64, n_blocks=1))


def _net_v2(**kw) -> PerfectNetV2:
    return PerfectNetV2(NetConfig(d_model=64, n_blocks=1, global_dim=fast.GLOBAL_DIM_V2, **kw))


SEARCH = SearchConfig(n_simulations=8)
PLAY = SelfPlayConfig(cheap_sims=4, full_fraction=0.5)


def test_play_games_records_and_targets() -> None:
    net = _net_v2()
    tables = [
        TableSpec("self_interest", Regime.self_interest()),
        TableSpec("versus", Regime.versus(2), versus_attackers(2)),
    ]
    out = play_games(net, [4, 5], SEARCH, SelfPlayConfig(cheap_sims=4, full_fraction=1.0), tables=tables)
    for (shard, scores), table in zip(out, tables):
        n = shard_size(shard)
        if table.regime.is_versus:
            assert 1 <= n <= 13  # only the defender is recorded (self-preservation, no targeting rows)
        else:
            assert 30 <= n <= DECK_SIZE  # forced single-card moves are not recorded
        assert shard["locations"].shape == (n, DECK_SIZE) and shard["globals"].shape == (n, fast.GLOBAL_DIM_V2)
        pi, mask = shard["pi"], shard["legal_mask"]
        assert torch.allclose(pi.sum(dim=1), torch.ones(n), atol=1e-5)
        assert (pi[~mask] == 0).all()
        assert (shard["policy_weight"] == 1).all()  # full_fraction=1: defender and self-interest rows both train the policy
        assert sum(scores) in (26, 78)
        # value target is the true round result rotated to each row's actor (actor = relative seat 0 of the globals)
        z_abs = normalize_scores(scores)
        assert all(np.isclose(sorted(shard["z"][i].tolist()), sorted(z_abs.tolist())).all() for i in range(n))
        assert (shard["regime"] == table.regime.kind).all()
        if table.regime.is_versus:
            assert (shard["target"] == 0).all()  # actor is the defender
            ex = shard["exact"]
            assert (ex.sum(1) <= 1).all()
        else:
            assert (shard["target"] == -1).all()
            ex = shard["exact"]
            assert ((ex.sum(1) == 0) | (ex.sum(1) == 4)).all()
        # exact rows carry the solver's value and an exact optimal-move policy
        ex_rows = shard["exact"].any(1)
        if ex_rows.any():
            assert (shard["n_sims"][ex_rows] == 0).all()
        assert shard["ownership"].shape == (n, 14) and shard["ownership"].min() >= 0 and shard["ownership"].max() <= 3


def test_mixed_and_passed_tables() -> None:
    net = _net_v2()
    tables = [
        TableSpec("mixed", Regime.self_interest(), (None, "random", "human", None)),
        TableSpec("passed", Regime.versus(1), versus_attackers(1), passed=True),
    ]
    out = play_games(net, [7, 8], SEARCH, PLAY, tables=tables)
    (mixed, s1), (passed, s2) = out
    assert shard_size(mixed) <= 26  # only the two network seats contribute
    assert sum(s1) in (26, 78) and sum(s2) in (26, 78)
    assert 1 <= shard_size(passed) <= 13  # passed + versus: defender only


def test_draw_table_mix() -> None:
    cfg = SelfPlayConfig(weak_checkpoints=())
    kinds = [draw_table(np.random.default_rng(s), cfg).kind for s in range(400)]
    frac = {k: kinds.count(k) / 400 for k in ("self_interest", "versus", "mixed", "passed")}
    assert abs(frac["self_interest"] - 0.45) < 0.1 and abs(frac["versus"] - 0.35) < 0.1
    assert frac["mixed"] > 0 and frac["passed"] > 0
    t = draw_table(np.random.default_rng(3), SelfPlayConfig(p_self_interest=0, p_versus=0, p_mixed=1, p_passed=0))
    assert t.kind == "mixed" and 1 <= sum(w is not None for w in t.weak) <= 2
    vs = draw_table(np.random.default_rng(1), SelfPlayConfig(p_self_interest=0, p_versus=1, p_mixed=0, p_passed=0))
    assert vs.kind == "versus" and vs.weak == versus_attackers(vs.regime.target)
    assert vs.weak.count("malicious") == 3 and vs.weak[vs.regime.target] is None
    passed_vs = [
        draw_table(np.random.default_rng(s), SelfPlayConfig(p_self_interest=0, p_versus=1, p_mixed=0, p_passed=1))
        for s in range(40)
    ]
    versus_passed = [t for t in passed_vs if t.regime.is_versus]
    assert versus_passed and all(t.weak == versus_attackers(t.regime.target) for t in versus_passed)


def test_versus_table_search_only_on_defender(monkeypatch) -> None:
    """Attackers are the dump ruleset: the net is only searched on the defender's turn."""
    net = _net_v2()
    seen: list[int] = []
    orig = Searcher.new_search

    def wrapped(self, state, regime, **kw):
        seen.append(state.to_move)
        return orig(self, state, regime, **kw)

    monkeypatch.setattr(Searcher, "new_search", wrapped)
    table = TableSpec("versus", Regime.versus(2), versus_attackers(2))
    play_games(net, [11], SEARCH, SelfPlayConfig(cheap_sims=2, full_fraction=1.0), tables=[table])
    assert seen and all(seat == 2 for seat in seen)


def test_with_malicious_attackers_fills_versus_spec() -> None:
    raw = TableSpec("versus", Regime.versus(0))
    filled = with_malicious_attackers(raw)
    assert filled.weak == versus_attackers(0)


def test_generate_games_merges_and_saves(tmp_path: Path) -> None:
    net = _net_v2()
    shard, scores = generate_games(net, 2, base_seed=10, search_cfg=SEARCH, play_cfg=PLAY, workers=1)
    assert shard_size(shard) > 0 and len(scores) == 2
    path = save_shard(tmp_path / "shards" / "iter_0000.pt", shard)
    loaded = load_shard(path)
    assert shard_size(loaded) == shard_size(shard)
    buffer = ReplayBuffer.from_directory(tmp_path / "shards", window=5)
    assert len(buffer) == shard_size(shard)
    batches = list(buffer.minibatches(40, np.random.default_rng(0)))
    assert sum(b["z"].shape[0] for b in batches) == shard_size(shard)
    assert "ownership" in batches[0] and "root_value" in batches[0]


def test_generate_games_multiprocess() -> None:
    net = _net_v2()
    shard, scores = generate_games(net, 4, base_seed=20, search_cfg=SEARCH, play_cfg=SelfPlayConfig(cheap_sims=4, games_per_batch=2), workers=2)
    assert len(scores) == 4 and shard_size(shard) > 0


def test_points_to_bins_two_hot() -> None:
    d = points_to_bins(torch.tensor([[0.0, 3.25, 26.0, 30.0]]))
    assert d.shape == (1, 4, 27)
    assert torch.allclose(d.sum(-1), torch.ones(1, 4))
    assert d[0, 0, 0] == 1 and torch.isclose(d[0, 1, 3], torch.tensor(0.75)) and torch.isclose(d[0, 1, 4], torch.tensor(0.25))
    assert d[0, 2, 26] == 1 and d[0, 3, 26] == 1


def test_cosine_lr_schedule() -> None:
    assert cosine_lr(1.0, 0.0, warmup=0.0) == 1.0
    assert abs(cosine_lr(1.0, 1.0, min_ratio=0.1) - 0.1) < 1e-9
    assert cosine_lr(1.0, 0.01, warmup=0.1) < cosine_lr(1.0, 0.1, warmup=0.1)


def test_train_step_reduces_loss_v2(tmp_path: Path) -> None:
    net = _net_v2()
    shard, _ = generate_games(net, 2, base_seed=3, search_cfg=SEARCH, play_cfg=PLAY, workers=1)
    save_shard(tmp_path / "s" / "iter_0000.pt", shard)
    buffer = ReplayBuffer.from_directory(tmp_path / "s", window=0)
    batch = {k: buffer.data[k] for k in buffer.keys}
    net.eval()
    with torch.no_grad():
        before, stats = policy_value_loss(net, batch)
    assert torch.isfinite(before)
    assert set(stats) >= {"policy_loss", "value_loss", "ownership_loss", "policy_top1", "value_mae_points_self"}
    ema = EMA(net, 0.9)
    train_on_buffer(net, buffer, TrainConfig(epochs=8, batch_size=64, lr=1e-3), rng=np.random.default_rng(0), ema=ema)
    with torch.no_grad():
        after, _ = policy_value_loss(net, batch)
    assert float(after) < float(before)
    avg = ema.averaged(net)
    with torch.no_grad():
        ema_loss, _ = policy_value_loss(avg, batch)
    assert torch.isfinite(ema_loss)


def test_v1_net_trains_on_v2_rows(tmp_path: Path) -> None:
    """Old-generation nets ignore the extra globals and auxiliary targets."""
    net = _net()
    shard, _ = generate_games(_net_v2(), 1, base_seed=3, search_cfg=SEARCH, play_cfg=PLAY, workers=1)
    save_shard(tmp_path / "s" / "iter_0000.pt", shard)
    buffer = ReplayBuffer.from_directory(tmp_path / "s", window=0)
    stats = train_on_buffer(net, buffer, TrainConfig(epochs=1, batch_size=64), rng=np.random.default_rng(0))
    assert np.isfinite(stats["loss"]) and stats["ownership_loss"] == 0.0


def test_run_match_stats(tmp_path: Path) -> None:
    from hearts.perfect.arena import AgentSpec, run_match
    from hearts.perfect.model import save_checkpoint

    ckpt = tmp_path / "c.pt"
    save_checkpoint(ckpt, _net(), {"iteration": 0})
    stats = run_match(
        AgentSpec(kind="mcts", checkpoint=str(ckpt), sims=4),
        AgentSpec(kind="random"),
        6,
        seats_a_per_game=3,
        base_seed=1,
        workers=1,
    )
    assert stats.n_games == 6 and stats.seats_a_per_game == 3
    assert all(len(o.seats_a) == 3 for o in stats.outcomes)
    # Seats rotate so every seat hosts A across games.
    assert {s for o in stats.outcomes for s in o.seats_a} == {0, 1, 2, 3}
    assert 0.0 <= stats.a_lowest_rate <= 1.0
    assert abs(stats.diff - (stats.mean_b - stats.mean_a)) < 1e-9
    assert all(sum(o.scores) in (26, 78) for o in stats.outcomes)
    policy_stats = run_match(AgentSpec(kind="policy", checkpoint=str(ckpt)), AgentSpec(kind="random"), 2, workers=1)
    assert policy_stats.n_games == 2


def test_arena_runs() -> None:
    net = _net()
    res = evaluate(PolicyAgent(net), RandomAgent(), 2, base_seed=1)
    assert res.n_games == 2 and len(res.per_game) == 2
    from hearts.perfect.search import SearchConfig

    res2 = evaluate(MCTSAgent(net, SearchConfig(n_simulations=4)), RandomAgent(), 1)
    assert res2.n_games == 1


def test_cli_one_iteration(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "perfect_self_play.py"
    out = tmp_path / "run"
    cmd = [
        sys.executable, str(script), "--out", str(out), "--iterations", "1", "--games", "2", "--sims", "4",
        "--cheap-sims", "2", "--workers", "1", "--epochs", "1", "--batch-size", "32", "--d-model", "32", "--blocks", "1",
        "--heads", "2", "--device", "cpu", "--gate-games", "8", "--gate-sims", "2", "--gate-oracle-n", "4",
        "--oracle-dir", str(tmp_path / "oracle"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr
    assert (out / "latest.pt").exists()
    assert (out / "ckpt_0000.pt").exists()
    assert (out / "shards" / "iter_0000.pt").exists()
    assert (out / "log.jsonl").exists()
    assert (out / "learner.pt").exists()
    # Resume continues from iteration 1.
    proc2 = subprocess.run(cmd + ["--resume", "auto"], capture_output=True, text=True, timeout=600)
    assert proc2.returncode == 0, proc2.stderr
    assert (out / "ckpt_0001.pt").exists()
