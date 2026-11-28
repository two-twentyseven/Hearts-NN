"""PerfectNetV2: shapes, value semantics, checkpoint round-trips, and use inside the search."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hearts.perfect import fast
from hearts.perfect.model import (
    NUM_POINT_CARDS,
    NetConfig,
    PerfectNet,
    PerfectNetV2,
    load_checkpoint,
    save_checkpoint,
)
from hearts.perfect.regimes import Regime
from hearts.perfect.search import NetEvaluator, SearchConfig, Searcher


def _batch(n: int = 5, regime: str = "versus", target: int = 2):
    states = [fast.random_playout(fast.new_hold_round_fast(seed=s), s, 30) for s in range(n)]
    loc, glob = fast.encode_batch(states, regimes=[regime] * n, targets=[target] * n)
    masks = np.stack([fast.legal_mask_array(s) for s in states])
    return torch.from_numpy(loc.astype(np.int64)), torch.from_numpy(glob), torch.from_numpy(masks)


@pytest.mark.parametrize("arch", ["mlp", "transformer"])
def test_v2_shapes_and_value_range(arch):
    torch.manual_seed(0)
    net = PerfectNetV2(NetConfig(d_model=48, n_blocks=2, n_heads=4, arch=arch, global_dim=fast.GLOBAL_DIM_V2)).eval()
    locs, globs, masks = _batch()
    out = net(locs, globs, legal_mask=masks)
    assert out.logits.shape == (5, 52)
    assert torch.isinf(out.logits[~masks]).all() and torch.isfinite(out.logits[masks]).all()
    assert out.values.shape == (5,)
    assert out.value_logits is None
    assert out.ownership_logits.shape == (5, NUM_POINT_CARDS, 4)
    assert (out.values.abs() <= 1.5 + 1e-5).all()
    # single-sample call squeezes
    single = net(locs[0], globs[0], legal_mask=masks[0])
    assert single.logits.shape == (52,) and single.values.shape == ()


def test_legacy_categorical_checkpoint_loads(tmp_path):
    net = PerfectNetV2(NetConfig(d_model=32, n_blocks=1, ownership=False, global_dim=fast.GLOBAL_DIM_V2))
    net.use_legacy_categorical_value()
    save_checkpoint(tmp_path / "legacy.pt", net, {"iteration": 4})
    loaded, meta = load_checkpoint(tmp_path / "legacy.pt")
    assert loaded.legacy_categorical and meta["iteration"] == 4
    locs, globs, masks = _batch(2)
    out = loaded.eval()(locs, globs, legal_mask=masks)
    assert out.values.shape == (2, 4)
    assert out.value_logits.shape == (2, 4, 27)


def test_v2_scalar_value_and_no_ownership_options():
    net = PerfectNetV2(NetConfig(d_model=32, n_blocks=1, categorical_value=False, ownership=False, global_dim=fast.GLOBAL_DIM_V2))
    locs, globs, masks = _batch(2)
    out = net(locs, globs, legal_mask=masks)
    assert out.value_logits is None and out.ownership_logits is None
    assert out.values.shape == (2,)


def test_v2_rejects_wrong_global_dim():
    net = PerfectNetV2(NetConfig(d_model=32, n_blocks=1, global_dim=fast.GLOBAL_DIM_V2))
    locs, globs, masks = _batch(2)
    with pytest.raises(ValueError):
        net(locs, globs[:, :18], legal_mask=masks)


def test_checkpoint_round_trip_both_generations(tmp_path):
    v1 = PerfectNet(NetConfig(d_model=32, n_blocks=1))
    save_checkpoint(tmp_path / "v1.pt", v1, {"iteration": 3})
    # a pre-v2 file has no net_version key and only the three original config fields
    payload = torch.load(tmp_path / "v1.pt", weights_only=False)
    del payload["net_version"]
    payload["net_config"] = {k: payload["net_config"][k] for k in ("d_model", "n_blocks", "dropout")}
    torch.save(payload, tmp_path / "v1_old.pt")
    loaded, meta = load_checkpoint(tmp_path / "v1_old.pt")
    assert isinstance(loaded, PerfectNet) and meta["iteration"] == 3 and loaded.global_dim == 18

    v2 = PerfectNetV2(NetConfig(d_model=32, n_blocks=1, arch="transformer", n_heads=4, global_dim=fast.GLOBAL_DIM_V2))
    save_checkpoint(tmp_path / "v2.pt", v2, {"iteration": 7})
    loaded2, meta2 = load_checkpoint(tmp_path / "v2.pt")
    assert isinstance(loaded2, PerfectNetV2) and loaded2.config.arch == "transformer" and meta2["iteration"] == 7
    locs, globs, masks = _batch(2)
    a, b = v2.eval()(locs, globs, masks), loaded2.eval()(locs, globs, masks)
    assert torch.allclose(a.logits[masks], b.logits[masks]) and torch.allclose(a.values, b.values)


def test_regime_does_not_change_net_output():
    torch.manual_seed(1)
    net = PerfectNetV2(NetConfig(d_model=48, n_blocks=2, global_dim=fast.GLOBAL_DIM_V2)).eval()
    states = [fast.random_playout(fast.new_hold_round_fast(seed=0), 0, 30)]
    ev = NetEvaluator(net)
    p_self, v_self = ev.evaluate(states, [Regime.self_interest()])
    p_vs, v_vs = ev.evaluate(states, [Regime.versus(1)])
    assert np.allclose(p_self[0], p_vs[0]) and np.allclose(v_self[0], v_vs[0])
    # Same position is one cache entry. The regime is applied later, by the search utility matrix.
    assert ev.misses == 1 and ev.hits == 1 and len(ev.cache) == 1


@pytest.mark.parametrize("arch", ["mlp", "transformer"])
def test_v2_drives_the_search(arch):
    torch.manual_seed(0)
    net = PerfectNetV2(NetConfig(d_model=48, n_blocks=1, n_heads=4, arch=arch, global_dim=fast.GLOBAL_DIM_V2)).eval()
    fs = fast.random_playout(fast.new_hold_round_fast(seed=3), 3, 36)
    res = Searcher(net, SearchConfig(n_simulations=24), seed=0).search(fs, Regime.versus(fs.to_move))
    assert res.chosen in fs.legal_moves()
    assert res.visit_counts.sum() > 0
