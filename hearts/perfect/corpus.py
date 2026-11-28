from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

# v1 rows (iteration 0..39 of the first run) carry exactly these keys.
SAMPLE_KEYS = ("locations", "globals", "legal_mask", "pi", "z")

# v2 rows add search/regime metadata and auxiliary targets (all per-row tensors):
#   z            (N,4)  final normalized outcome, acting seat's order
#   root_value   (N,4)  search root value (mean backed-up, or exact solver value), acting seat's order
#   exact        (N,4)  bool: entries of root_value that are exact solver values
#   ownership    (N,14) int8: relative seat that ended up with each point card (13 hearts, then QS)
#   regime       (N,)   int8: 0 self_interest, 1 versus
#   target       (N,)   int8: relative seat of the versus target (0 = the actor itself), -1 otherwise
#   policy_weight(N,)   float32: 1 for full-budget / exact self-preservation moves (including the versus defender); 0 for cheap moves
#   n_sims       (N,)   int16: simulations the recorded search ran (0 when the root was solved exactly)
V2_KEYS = SAMPLE_KEYS + ("root_value", "exact", "ownership", "regime", "target", "policy_weight", "n_sims")

_DTYPES = {
    "locations": torch.int8,
    "globals": torch.float32,
    "legal_mask": torch.bool,
    "pi": torch.float32,
    "z": torch.float32,
    "root_value": torch.float32,
    "exact": torch.bool,
    "ownership": torch.int8,
    "regime": torch.int8,
    "target": torch.int8,
    "policy_weight": torch.float32,
    "n_sims": torch.int16,
}


def make_shard(
    locations: np.ndarray,
    globals_: np.ndarray,
    legal_mask: np.ndarray,
    pi: np.ndarray,
    z: np.ndarray,
    meta: dict | None = None,
    **extra: np.ndarray,
) -> dict:
    """Pack per-decision arrays into a shard dict of tensors.

    Shapes: locations (N,52), globals (N,G), legal_mask (N,52), pi (N,52), z (N,4); ``extra`` may
    carry any of the v2 keys with a matching first dimension.
    """
    n = locations.shape[0]
    arrays = {"locations": locations, "globals": globals_, "legal_mask": legal_mask, "pi": pi, "z": z, **extra}
    for name, arr in arrays.items():
        if arr.shape[0] != n:
            raise ValueError(f"{name} has {arr.shape[0]} rows, expected {n}")
        if name not in _DTYPES:
            raise ValueError(f"unknown shard key {name!r}")
    out = {k: torch.from_numpy(np.ascontiguousarray(v)).to(_DTYPES[k]) for k, v in arrays.items()}
    out["meta"] = dict(meta or {})
    return out


def tensor_keys(shard: dict) -> tuple[str, ...]:
    return tuple(k for k, v in shard.items() if isinstance(v, torch.Tensor))


def concat_shards(shards: list[dict]) -> dict:
    """Concatenate shards on the keys they all share (so v1 and v2 shards can be mixed)."""
    if not shards:
        raise ValueError("No shards to concatenate")
    keys = [k for k in tensor_keys(shards[0]) if all(k in s for s in shards)]
    out = {k: torch.cat([s[k] for s in shards], dim=0) for k in keys}
    out["meta"] = {"sources": [s.get("meta", {}) for s in shards]}
    return out


def shard_size(shard: dict) -> int:
    return int(shard["z"].shape[0])


def save_shard(path: Path | str, shard: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(shard, path)
    return path


def load_shard(path: Path | str) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def list_shards(directory: Path | str) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        return []
    return sorted(directory.glob("*.pt"))


class ReplayBuffer:
    """Concatenation of the most recent shards, served as shuffled minibatches."""

    def __init__(self, shards: list[dict]) -> None:
        self.data = concat_shards(shards)
        self.keys = tensor_keys(self.data)

    @classmethod
    def from_directory(cls, directory: Path | str, window: int) -> ReplayBuffer:
        paths = list_shards(directory)
        if window > 0:
            paths = paths[-window:]
        if not paths:
            raise FileNotFoundError(f"No shards in {directory}")
        return cls([load_shard(p) for p in paths])

    def __len__(self) -> int:
        return shard_size(self.data)

    def minibatches(self, batch_size: int, rng: np.random.Generator) -> Iterator[dict[str, Tensor]]:
        n = len(self)
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = torch.from_numpy(order[start : start + batch_size])
            yield {k: self.data[k][idx] for k in self.keys}
