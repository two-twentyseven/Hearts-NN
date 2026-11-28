from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import AdamW

from hearts.perfect.corpus import ReplayBuffer
from hearts.perfect.encode import POINTS_PER_ROUND
from hearts.perfect.model import VALUE_BINS, AnyPerfectNet, self_interest_advantage


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 1
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    c_v: float = 1.0  # value loss weight
    c_own: float = 0.5  # ownership auxiliary loss weight (v2 rows only)
    value_mix: float = 0.5  # value target = (1 - mix) * final outcome + mix * search root value (exact entries override)
    grad_clip: float = 1.0
    ema_decay: float = 0.995  # per optimizer step; 0 disables the EMA copy


# ----------------------------------------------------------------------------- targets
def value_targets(batch: dict[str, Tensor], mix: float) -> Tensor:
    """Per-seat normalized score targets in [-1, 1] from a batch (v1 rows: just ``z``)."""
    z = batch["z"]
    if "root_value" not in batch:
        return z
    rv = batch["root_value"]
    target = (1.0 - mix) * z + mix * rv
    if "exact" in batch:
        target = torch.where(batch["exact"], rv, target)
    return target


def points_to_bins(points: Tensor) -> Tensor:
    """Soft two-hot distribution over integer point bins 0..26 for (possibly fractional) points."""
    points = points.clamp(0.0, VALUE_BINS - 1.0)
    lo = points.floor()
    frac = points - lo
    lo_idx = lo.to(torch.long)
    hi_idx = (lo_idx + 1).clamp(max=VALUE_BINS - 1)
    dist = torch.zeros(*points.shape, VALUE_BINS, dtype=torch.float32, device=points.device)
    dist.scatter_add_(-1, lo_idx.unsqueeze(-1), (1.0 - frac).unsqueeze(-1))
    dist.scatter_add_(-1, hi_idx.unsqueeze(-1), frac.unsqueeze(-1))
    return dist


# ----------------------------------------------------------------------------- loss
def policy_value_loss(
    net: AnyPerfectNet,
    batch: dict[str, Tensor],
    *,
    c_v: float = 1.0,
    c_own: float = 0.5,
    value_mix: float = 0.5,
) -> tuple[Tensor, dict[str, float]]:
    """Weighted policy cross-entropy + value loss (+ ownership cross-entropy for v2 nets on v2 rows).

    v1 value loss is MSE on the four normalized scores. v2 value loss is MSE on the acting seat's
    self-interest advantage (own points versus the opponents' mean).
    """
    device = net.device
    locations = batch["locations"].to(device=device, dtype=torch.long)
    globals_ = batch["globals"].to(device)
    gdim = int(getattr(net, "global_dim", globals_.shape[-1]))
    if globals_.shape[-1] != gdim:
        if globals_.shape[-1] < gdim:
            raise ValueError(f"rows have {globals_.shape[-1]} globals but the net expects {gdim}")
        globals_ = globals_[:, :gdim]
    mask = batch["legal_mask"].to(device)
    pi = batch["pi"].to(device)
    weights = batch["policy_weight"].to(device) if "policy_weight" in batch else torch.ones(pi.shape[0], device=device)
    target_v = value_targets({k: v.to(device) for k, v in batch.items() if isinstance(v, Tensor)}, value_mix)

    out = net(locations, globals_, legal_mask=mask)
    log_probs = torch.log_softmax(out.logits, dim=-1)
    log_probs = torch.where(mask, log_probs, torch.zeros_like(log_probs))
    per_row_ce = -(pi * log_probs).sum(dim=-1)
    wsum = weights.sum().clamp_min(1.0)
    policy_loss = (per_row_ce * weights).sum() / wsum

    scalar_value = out.values.dim() == 1 or out.values.shape[-1] == 1
    pred_v = out.values.view(-1) if scalar_value else out.values
    if scalar_value:
        target_adv = self_interest_advantage(target_v)
        value_loss = nn.functional.mse_loss(pred_v, target_adv)
    elif out.value_logits is not None:
        target_points = (POINTS_PER_ROUND / 2.0) * (1.0 - target_v)
        target_dist = points_to_bins(target_points)
        value_loss = -(target_dist * torch.log_softmax(out.value_logits, dim=-1)).sum(-1).mean()
    else:
        value_loss = nn.functional.mse_loss(pred_v, target_v)
    loss = policy_loss + c_v * value_loss

    own_loss = torch.zeros((), device=device)
    if out.ownership_logits is not None and "ownership" in batch:
        own_target = batch["ownership"].to(device=device, dtype=torch.long)
        own_loss = nn.functional.cross_entropy(out.ownership_logits.reshape(-1, out.ownership_logits.shape[-1]), own_target.reshape(-1))
        loss = loss + c_own * own_loss

    with torch.no_grad():
        if scalar_value:
            # |advantage| * 13 is the error in "my points minus the table mean".
            abs_err_points = (pred_v - self_interest_advantage(target_v)).abs() * (POINTS_PER_ROUND / 2.0)
            abs_err_final = (pred_v - self_interest_advantage(batch["z"].to(device))).abs() * (POINTS_PER_ROUND / 2.0)
        else:
            abs_err_points = (pred_v - target_v).abs() * (POINTS_PER_ROUND / 2.0)
            abs_err_final = (pred_v - batch["z"].to(device)).abs() * (POINTS_PER_ROUND / 2.0)
        target_entropy = -(pi * torch.log(pi.clamp_min(1e-12))).sum(dim=-1)
        top1 = (out.logits.argmax(dim=-1) == pi.argmax(dim=-1)).float()
        recorded = weights > 0
        top1_recorded = top1[recorded].mean() if recorded.any() else top1.mean()
        own_acc = float("nan")
        if out.ownership_logits is not None and "ownership" in batch:
            own_acc = float((out.ownership_logits.argmax(-1) == own_target).float().mean())
    return loss, {
        "loss": float(loss.detach()),
        "policy_loss": float(policy_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "ownership_loss": float(own_loss.detach()),
        "ownership_acc": own_acc,
        "value_mae_points_self": float((abs_err_points[:, 0] if abs_err_points.dim() > 1 else abs_err_points).mean()),
        "value_mae_points_all": float(abs_err_points.mean()),
        "value_mae_points_final": float(abs_err_final.mean()),
        "policy_top1": float(top1_recorded),
        "target_entropy": float((target_entropy * weights).sum() / wsum),
        "policy_rows_frac": float(recorded.float().mean()),
    }


# ----------------------------------------------------------------------------- optimizer / schedule / EMA
def make_optimizer(net: AnyPerfectNet, cfg: TrainConfig) -> AdamW:
    return AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def cosine_lr(base_lr: float, progress: float, min_ratio: float = 0.1, warmup: float = 0.0) -> float:
    """Cosine decay from ``base_lr`` to ``min_ratio * base_lr`` over progress in [0, 1], optional linear warm-up."""
    progress = min(max(progress, 0.0), 1.0)
    if warmup > 0 and progress < warmup:
        return base_lr * max(progress / warmup, 0.05)
    p = 0.0 if warmup >= 1 else (progress - warmup) / max(1.0 - warmup, 1e-9)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p)))


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


class EMA:
    """Exponential moving average of a network's parameters (the weights that play)."""

    def __init__(self, net: AnyPerfectNet, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def update(self, net: AnyPerfectNet) -> None:
        for k, v in net.state_dict().items():
            s = self.shadow[k]
            if v.dtype.is_floating_point:
                s.mul_(self.decay).add_(v.detach().to(s.device), alpha=1.0 - self.decay)
            else:
                s.copy_(v)

    def copy_to(self, net: AnyPerfectNet) -> None:
        net.load_state_dict(self.shadow)

    def averaged(self, net: AnyPerfectNet) -> AnyPerfectNet:
        clone = copy.deepcopy(net)
        clone.load_state_dict({k: v.to(next(clone.parameters()).device) for k, v in self.shadow.items()})
        return clone.eval()

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": {k: v.cpu() for k, v in self.shadow.items()}}

    @classmethod
    def from_state_dict(cls, net: AnyPerfectNet, state: dict) -> EMA:
        ema = cls(net, float(state["decay"]))
        ema.shadow = {k: v.clone().to(ema.shadow[k].device) for k, v in state["shadow"].items()}
        return ema


# ----------------------------------------------------------------------------- loop
def train_on_buffer(
    net: AnyPerfectNet,
    buffer: ReplayBuffer,
    cfg: TrainConfig,
    *,
    optimizer: AdamW | None = None,
    rng: np.random.Generator | None = None,
    ema: EMA | None = None,
    max_steps: int = 0,
) -> dict[str, float]:
    """Run ``cfg.epochs`` passes of minibatch SGD over the buffer; return mean stats of the last epoch."""
    rng = rng if rng is not None else np.random.default_rng()
    opt = optimizer or make_optimizer(net, cfg)
    net.train()
    last: dict[str, float] = {}
    total_steps = 0
    for _ in range(cfg.epochs):
        sums: dict[str, float] = {}
        steps = 0
        for batch in buffer.minibatches(cfg.batch_size, rng):
            opt.zero_grad(set_to_none=True)
            loss, stats = policy_value_loss(net, batch, c_v=cfg.c_v, c_own=cfg.c_own, value_mix=cfg.value_mix)
            loss.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(net.parameters(), cfg.grad_clip)
            opt.step()
            if ema is not None:
                ema.update(net)
            for k, v in stats.items():
                if not math.isnan(v):
                    sums[k] = sums.get(k, 0.0) + v
            steps += 1
            total_steps += 1
            if max_steps and total_steps >= max_steps:
                break
        last = {k: v / max(steps, 1) for k, v in sums.items()}
        last["steps"] = float(steps)
        last["samples"] = float(len(buffer))
        last["lr"] = float(opt.param_groups[0]["lr"])
        if max_steps and total_steps >= max_steps:
            break
    net.eval()
    return last


__all__ = [
    "EMA",
    "TrainConfig",
    "cosine_lr",
    "make_optimizer",
    "points_to_bins",
    "policy_value_loss",
    "set_lr",
    "train_on_buffer",
    "value_targets",
]
