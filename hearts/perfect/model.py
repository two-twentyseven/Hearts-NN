from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import Tensor, nn

from hearts.perfect.encode import GLOBAL_DIM, NUM_LOCATIONS, POINTS_PER_ROUND, PerfectObs
from hearts.rules import NUM_PLAYERS
from hearts.state import DECK_SIZE


@dataclass
class PerfectOutput:
    logits: Tensor  # (B, 52); illegal entries are -inf when a mask is given
    values: Tensor  # v1: (B, 4) normalized score per seat. v2: (B,) self-interest advantage of the acting seat
    value_logits: Tensor | None = None  # unused by v2; kept for older call sites
    ownership_logits: Tensor | None = None  # (B, 14, 4) which relative seat ends up with each point card (v2)


VALUE_BINS = 27  # points 0..26 per seat (a shot moon gives 26 to each other seat)
# z_i - mean(z) spans [-1.5, 1.5]: a moon shooter is +1.5, hogging all 26 is -1.5.
ADVANTAGE_LIMIT = 1.5
POINT_CARD_IDS = tuple(range(26, 39)) + (49,)  # 13 hearts then the queen of spades (card ids)
NUM_POINT_CARDS = len(POINT_CARD_IDS)


@dataclass(frozen=True)
class NetConfig:
    d_model: int = 512
    n_blocks: int = 4
    dropout: float = 0.0
    # --- v2 only (PerfectNet ignores these) ---
    arch: str = "mlp"  # "mlp" (residual MLP over the flattened encoding) | "transformer" (card tokens)
    global_dim: int = GLOBAL_DIM  # 18 = v1 globals; v2 callers pass fast.GLOBAL_DIM_V2 (27)
    n_heads: int = 6  # transformer only
    ff_mult: int = 4  # transformer only: feed-forward width multiplier
    categorical_value: bool = True  # v1 checkpoints only; v2 always predicts one self-interest advantage
    ownership: bool = True  # auxiliary head: final owner of each point card

    def to_dict(self) -> dict:
        return asdict(self)


class ResidualBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.ff(self.norm(x))


class PerfectNet(nn.Module):
    """Batched residual MLP over the perfect-information encoding.

    Input: ``locations`` (B, 52) long in 0..11 and ``globals`` (B, GLOBAL_DIM).
    Output: 52 policy logits and a 4-vector value (one entry per relative seat).
    """

    def __init__(self, config: NetConfig | None = None, **overrides) -> None:
        super().__init__()
        cfg = config or NetConfig()
        if overrides:
            cfg = NetConfig(**{**cfg.to_dict(), **overrides})
        self.config = cfg
        in_dim = DECK_SIZE * NUM_LOCATIONS + GLOBAL_DIM
        self.input = nn.Linear(in_dim, cfg.d_model)
        self.blocks = nn.ModuleList(
            [ResidualBlock(cfg.d_model, cfg.dropout) for _ in range(cfg.n_blocks)]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.policy_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, DECK_SIZE),
        )
        self.value_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, NUM_PLAYERS),
            nn.Tanh(),
        )

    @property
    def device(self) -> torch.device:
        return self.input.weight.device

    def forward(
        self,
        locations: Tensor,
        globals_: Tensor,
        legal_mask: Tensor | None = None,
    ) -> PerfectOutput:
        squeeze = locations.dim() == 1
        if squeeze:
            locations = locations.unsqueeze(0)
            globals_ = globals_.unsqueeze(0)
            if legal_mask is not None:
                legal_mask = legal_mask.unsqueeze(0)
        device = self.device
        locations = locations.to(device=device, dtype=torch.long)
        globals_ = globals_.to(device=device, dtype=torch.float32)
        one_hot = nn.functional.one_hot(locations, NUM_LOCATIONS).to(torch.float32)
        x = torch.cat([one_hot.flatten(1), globals_], dim=-1)
        h = self.input(x)
        for block in self.blocks:
            h = block(h)
        h = self.final_norm(h)
        logits = self.policy_head(h)
        values = self.value_head(h)
        if legal_mask is not None:
            mask = legal_mask.to(device=device, dtype=torch.bool)
            logits = logits.masked_fill(~mask, float("-inf"))
        if squeeze:
            logits = logits.squeeze(0)
            values = values.squeeze(0)
        return PerfectOutput(logits=logits, values=values)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def global_dim(self) -> int:
        return GLOBAL_DIM

    @staticmethod
    def expected_values(out: PerfectOutput) -> Tensor:
        return out.values


# ----------------------------------------------------------------------------- v2
class TransformerBlock(nn.Module):
    """Pre-LN transformer encoder block."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


def self_interest_advantage(scores: Tensor) -> Tensor:
    """Acting player's ``z - mean(z)`` from a (..., 4) normalized-score vector.

    Higher is better. This is the same ranking as ``my points - mean(opponents' points)``
    (they differ by the constant factor 4/3) and as ``my points - table mean``.
    """
    return scores[..., 0] - scores.mean(dim=-1)


def advantage_to_relative_z(advantage) -> "np.ndarray":
    """Four relative z scores whose seat-0 utility equals ``advantage``.

    The other three seats share the remainder equally. Who among them holds the points
    is not a value-head output.
    """
    a = np.asarray(advantage, dtype=np.float64)
    z0 = 0.5 + a
    zo = 0.5 - a / 3.0
    return np.stack([z0, zo, zo, zo], axis=-1)


class PerfectNetV2(nn.Module):
    """One self-interest value and an ownership auxiliary head. The objective is not an input.

    Inputs: ``locations`` (B, 52) long in 0..11 and ``globals`` (B, config.global_dim). The v2
    globals (27) are the v1 block (round points, match points, leader, position in the trick,
    hearts broken, trick number) plus led suit, who is currently winning the trick, and points
    on the trick.

    Backbones: ``arch="mlp"`` is the residual MLP over the flattened one-hot encoding (fast on
    CPU, used inside the search); ``arch="transformer"`` uses one token per card (card embedding +
    location embedding + projected globals) plus a summary token, policy logit per card token.

    Heads: policy (52 logits); value: one number, the acting seat's ``z - mean(z)`` (equivalently,
    own points minus the opponents' mean); ownership: 14 x 4 softmax over the final owner of each
    point card (auxiliary target only).
    """

    def __init__(self, config: NetConfig | None = None, **overrides) -> None:
        super().__init__()
        cfg = config or NetConfig()
        if overrides:
            cfg = NetConfig(**{**cfg.to_dict(), **overrides})
        if cfg.arch not in ("mlp", "transformer"):
            raise ValueError(f"unknown arch {cfg.arch!r}")
        self.config = cfg
        d = cfg.d_model
        if cfg.arch == "mlp":
            self.input = nn.Linear(DECK_SIZE * NUM_LOCATIONS + cfg.global_dim, d)
            self.blocks = nn.ModuleList([ResidualBlock(d, cfg.dropout) for _ in range(cfg.n_blocks)])
            self.final_norm = nn.LayerNorm(d)
            self.policy_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, DECK_SIZE))
        else:
            self.card_embed = nn.Parameter(torch.randn(DECK_SIZE, d) * 0.02)
            self.loc_embed = nn.Embedding(NUM_LOCATIONS, d)
            self.global_proj = nn.Linear(cfg.global_dim, d)
            self.summary_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.blocks = nn.ModuleList(
                [TransformerBlock(d, cfg.n_heads, cfg.ff_mult, cfg.dropout) for _ in range(cfg.n_blocks)]
            )
            self.final_norm = nn.LayerNorm(d)
            self.policy_token_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.value_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.legacy_categorical = False  # trained 4-seat categorical checkpoints only
        self.ownership_head = (
            nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, NUM_POINT_CARDS * NUM_PLAYERS))
            if cfg.ownership
            else None
        )

    @property
    def device(self) -> torch.device:
        return self.value_head[0].weight.device

    @property
    def global_dim(self) -> int:
        return self.config.global_dim

    def use_legacy_categorical_value(self) -> None:
        """Swap in the 4-seat point distribution used by checkpoints trained before the scalar head."""
        d = self.config.d_model
        self.value_head = nn.Sequential(
            nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, NUM_PLAYERS * VALUE_BINS)
        )
        self.register_buffer("bin_points", torch.arange(VALUE_BINS, dtype=torch.float32), persistent=False)
        self.legacy_categorical = True

    def _trunk(self, locations: Tensor, globals_: Tensor) -> tuple[Tensor, Tensor]:
        """Return ``(policy_logits (B,52), summary (B,d))``."""
        if self.config.arch == "mlp":
            one_hot = nn.functional.one_hot(locations, NUM_LOCATIONS).to(torch.float32)
            h = self.input(torch.cat([one_hot.flatten(1), globals_], dim=-1))
            for block in self.blocks:
                h = block(h)
            h = self.final_norm(h)
            return self.policy_head(h), h
        bsz = locations.shape[0]
        tokens = self.card_embed.unsqueeze(0) + self.loc_embed(locations) + self.global_proj(globals_).unsqueeze(1)
        x = torch.cat([self.summary_token.expand(bsz, -1, -1), tokens], dim=1)  # (B, 53, d)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.policy_token_head(x[:, 1:]).squeeze(-1)
        return logits, x[:, 0]

    def forward(self, locations: Tensor, globals_: Tensor, legal_mask: Tensor | None = None) -> PerfectOutput:
        squeeze = locations.dim() == 1
        if squeeze:
            locations = locations.unsqueeze(0)
            globals_ = globals_.unsqueeze(0)
            if legal_mask is not None:
                legal_mask = legal_mask.unsqueeze(0)
        device = self.device
        locations = locations.to(device=device, dtype=torch.long)
        globals_ = globals_.to(device=device, dtype=torch.float32)
        if globals_.shape[-1] != self.config.global_dim:
            raise ValueError(f"expected {self.config.global_dim} global features, got {globals_.shape[-1]}")
        logits, h = self._trunk(locations, globals_)
        if legal_mask is not None:
            logits = logits.masked_fill(~legal_mask.to(device=device, dtype=torch.bool), float("-inf"))
        raw_value = self.value_head(h)
        value_logits: Tensor | None = None
        if self.legacy_categorical:
            value_logits = raw_value.view(-1, NUM_PLAYERS, VALUE_BINS)
            expected_points = torch.softmax(value_logits, dim=-1) @ self.bin_points
            values = 1.0 - expected_points / (POINTS_PER_ROUND / 2.0)
        else:
            # tanh keeps the untrained net inside the legal advantage range.
            values = torch.tanh(raw_value.squeeze(-1)) * ADVANTAGE_LIMIT
        own: Tensor | None = None
        if self.ownership_head is not None:
            own = self.ownership_head(h).view(-1, NUM_POINT_CARDS, NUM_PLAYERS)
        if squeeze:
            logits, values = logits.squeeze(0), values.squeeze(0)
            value_logits = None if value_logits is None else value_logits.squeeze(0)
            own = None if own is None else own.squeeze(0)
        return PerfectOutput(logits=logits, values=values, value_logits=value_logits, ownership_logits=own)

    @staticmethod
    def expected_values(out: PerfectOutput) -> Tensor:
        """Acting player's self-interest advantage, higher better, about [-1.5, 1.5]."""
        return out.values

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


AnyPerfectNet = PerfectNet | PerfectNetV2


def build_net(config: NetConfig, version: int = 2) -> AnyPerfectNet:
    return PerfectNetV2(config) if version >= 2 else PerfectNet(config)


def net_version(net: nn.Module) -> int:
    return 2 if isinstance(net, PerfectNetV2) else 1


def obs_to_tensors(obs: PerfectObs) -> tuple[Tensor, Tensor]:
    return (
        torch.from_numpy(np.ascontiguousarray(obs.locations)).to(torch.long),
        torch.from_numpy(np.ascontiguousarray(obs.globals)).to(torch.float32),
    )


def stack_obs(obs_list: list[PerfectObs]) -> tuple[Tensor, Tensor]:
    locs = torch.from_numpy(np.stack([o.locations for o in obs_list])).to(torch.long)
    globs = torch.from_numpy(np.stack([o.globals for o in obs_list])).to(torch.float32)
    return locs, globs


@torch.inference_mode()
def predict(
    net: AnyPerfectNet,
    obs_list: list[PerfectObs],
    legal_masks: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a batch of v1-encoded positions (v1 nets only; v2 nets take the fast encoder's
    globals, see ``hearts.perfect.agents.net_inputs`` / ``hearts.perfect.search.NetEvaluator``).

    Returns ``(priors, values)`` where ``priors`` is (B, 52) softmax over legal
    cards (zeros elsewhere) and ``values`` is (B, 4) in the acting player's seat order.
    """
    locs, globs = stack_obs(obs_list)
    if globs.shape[-1] != int(getattr(net, "global_dim", GLOBAL_DIM)):
        raise ValueError("predict() takes v1 observations; encode with hearts.perfect.fast for this network")
    mask = torch.from_numpy(np.stack(legal_masks))
    out = net(locs, globs, legal_mask=mask)
    priors = torch.softmax(out.logits, dim=-1)
    priors = torch.nan_to_num(priors, nan=0.0)
    return priors.cpu().numpy(), out.values.cpu().numpy()


def save_checkpoint(path, net: AnyPerfectNet, extra: dict | None = None) -> None:
    payload = {"model": net.state_dict(), "net_config": net.config.to_dict(), "net_version": net_version(net)}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path, map_location="cpu") -> tuple[AnyPerfectNet, dict]:
    """Load either generation of checkpoint (v1 files have no ``net_version`` key)."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    version = int(payload.get("net_version", 1))
    cfg = NetConfig(**payload["net_config"])
    net = build_net(cfg, version)
    state = payload["model"]
    head = state.get("value_head.2.weight") if isinstance(state, dict) else None
    if (
        isinstance(net, PerfectNetV2)
        and head is not None
        and int(head.shape[0]) == NUM_PLAYERS * VALUE_BINS
    ):
        net.use_legacy_categorical_value()
    net.load_state_dict(state)
    return net, payload
