"""Agents that play a ``FastState`` under a :class:`Regime` (used by the strength suite and the arena)."""

from __future__ import annotations

import numpy as np
import torch

from hearts.perfect.encode import GLOBAL_DIM, POINTS_PER_ROUND, rotate_to_absolute
from hearts.perfect.fast import FastState, encode_one, legal_mask_array
from hearts.perfect.model import PerfectNet, advantage_to_relative_z, load_checkpoint
from hearts.perfect.regimes import Regime
from hearts.perfect.strength import StrengthSpec
from hearts.rules import NUM_PLAYERS


def z_to_points(z: np.ndarray) -> np.ndarray:
    return (POINTS_PER_ROUND / 2.0) * (1.0 - np.asarray(z, dtype=np.float64))


def net_inputs(net: PerfectNet, state: FastState, acting: int, regime: Regime) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode one position for whichever network generation ``net`` is."""
    loc, glob = encode_one(state, acting, *regime.encode_args())
    locs = torch.from_numpy(loc.astype(np.int64))
    gdim = getattr(net, "global_dim", GLOBAL_DIM)
    globs = torch.from_numpy(np.ascontiguousarray(glob[:gdim]))
    mask = torch.from_numpy(legal_mask_array(state))
    return locs, globs, mask


class PolicyStrengthAgent:
    """Greedy raw policy head; value from the value head."""

    def __init__(self, net: PerfectNet, name: str) -> None:
        self.net = net.eval()
        self.name = name

    @torch.inference_mode()
    def act(self, state: FastState, regime: Regime) -> tuple[int, np.ndarray | None]:
        acting = state.to_move
        locs, globs, mask = net_inputs(self.net, state, acting, regime)
        out = self.net(locs, globs, legal_mask=mask)
        card = int(torch.argmax(out.logits).item())
        values_rel = self.net.expected_values(out) if hasattr(self.net, "expected_values") else out.values
        values_np = values_rel.detach().cpu().numpy()
        if values_np.shape[-1:] != (NUM_PLAYERS,):
            values_np = advantage_to_relative_z(values_np)
        z_abs = rotate_to_absolute(values_np, acting)
        return card, z_to_points(z_abs)


def load_any_checkpoint(path: str) -> PerfectNet:
    net, _ = load_checkpoint(path)
    return net.eval()


def strength_agent_from_checkpoint(spec: StrengthSpec):
    net = load_any_checkpoint(spec.checkpoint)
    if spec.kind == "policy":
        return PolicyStrengthAgent(net, spec.label)
    if spec.kind == "mcts":
        from hearts.perfect.search import SearchStrengthAgent

        return SearchStrengthAgent(net, spec.sims, spec.label, **spec.opts())
    raise ValueError(f"unknown strength agent kind {spec.kind!r}")


__all__ = [
    "PolicyStrengthAgent",
    "load_any_checkpoint",
    "net_inputs",
    "strength_agent_from_checkpoint",
    "z_to_points",
]
