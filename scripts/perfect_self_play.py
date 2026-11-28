#!/usr/bin/env python3
"""Perfect-information Hearts: self-play -> corpus -> train loop (v2).

Each iteration:
  1. play --games rounds with the current *best* net (Gumbel search + exact endgame solver) across a
     mix of tables: self-interested equals, versus(target) with three dump-ruleset attackers (only the
     defender's self-preservation moves are stored, and they train the policy), tables with weak seats,
     and deals that start from a heuristic pass; most moves get a cheap search, --full-fraction of
     recorded moves the full --sims budget and a policy target
  2. save the rows as a corpus shard under <out>/shards/
  3. train the learner on the last --replay-window shards (cosine LR, EMA weights)
  4. save <out>/ckpt_XXXX.pt (EMA weights) and <out>/learner.pt (raw weights + optimizer, for resume)
  5. gate: the new checkpoint becomes <out>/latest.pt (the net that plays) only if its oracle regret
     did not worsen and an arena match against the previous best is not lost at 95% confidence

Re-run with --resume auto (or a checkpoint path) to keep cycling.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from hearts.perfect import fast
from hearts.perfect.corpus import ReplayBuffer, save_shard
from hearts.perfect.gating import GateConfig, gate
from hearts.perfect.model import NetConfig, PerfectNetV2, load_checkpoint, save_checkpoint
from hearts.perfect.search import SearchConfig
from hearts.perfect.self_play import SelfPlayConfig, default_workers, generate_games
from hearts.perfect.train import EMA, TrainConfig, cosine_lr, make_optimizer, set_lr, train_on_buffer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("artifacts/perfect_v2"))
    p.add_argument("--resume", default=None, help="'auto' (newest learner.pt in --out) or a checkpoint path")
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--total-iterations", type=int, default=0, help="Length of the cosine LR schedule (0 = --iterations)")
    p.add_argument("--seed", type=int, default=0)
    # self-play
    p.add_argument("--games", type=int, default=256, help="Rounds per iteration")
    p.add_argument("--sims", type=int, default=400, help="Full search budget (recorded moves)")
    p.add_argument("--cheap-sims", type=int, default=100)
    p.add_argument("--full-fraction", type=float, default=0.25)
    p.add_argument("--no-record-cheap", action="store_true", help="Drop cheap-move rows entirely")
    p.add_argument("--algorithm", choices=["gumbel", "puct"], default="gumbel")
    p.add_argument("--max-considered", type=int, default=16)
    p.add_argument("--solver-cards-self", type=int, default=16)
    p.add_argument("--solver-cards-versus", type=int, default=24)
    p.add_argument("--solver-node-limit", type=int, default=400_000)
    p.add_argument("--p-self", type=float, default=0.45)
    p.add_argument("--p-versus", type=float, default=0.35)
    p.add_argument("--p-mixed", type=float, default=0.10)
    p.add_argument("--p-passed", type=float, default=0.10)
    p.add_argument("--weak-ckpts", type=int, default=2, help="Older checkpoints of this run usable as weak seats")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--temperature-cutoff", type=int, default=7, help="Trick number from which play is greedy")
    p.add_argument("--games-per-batch", type=int, default=64, help="Games per worker in flight at once (network batch size)")
    p.add_argument("--workers", type=int, default=0, help="Self-play processes (0 = cpu_count-1)")
    # training
    p.add_argument("--device", default="auto", help="Training device: auto | cpu | mps | cuda")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min-ratio", type=float, default=0.1)
    p.add_argument("--warmup-frac", type=float, default=0.03)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--c-v", type=float, default=1.0)
    p.add_argument("--c-own", type=float, default=0.5)
    p.add_argument("--value-mix", type=float, default=0.5)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--replay-window", type=int, default=12, help="Train on the last N shards (0 = all)")
    p.add_argument("--max-steps", type=int, default=0, help="Cap optimizer steps per iteration (0 = full epochs)")
    # model (new runs only)
    p.add_argument("--arch", choices=["mlp", "transformer"], default="mlp")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--blocks", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--scalar-value", action="store_true", help="tanh value head instead of categorical")
    p.add_argument("--no-ownership", action="store_true")
    # gating
    p.add_argument("--gate-games", type=int, default=120, help="Max arena games vs best (0 = no gating, always promote)")
    p.add_argument("--gate-sims", type=int, default=100)
    p.add_argument("--gate-oracle-n", type=int, default=200)
    p.add_argument("--gate-regret-tolerance", type=float, default=0.02)
    p.add_argument("--oracle-dir", type=Path, default=None, help="Where gate banks live (default: hearts.perfect.strength.DEFAULT_ORACLE_DIR)")
    p.add_argument("--threads", type=int, default=0, help="torch threads for training (0 = default)")
    return p.parse_args()


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def find_learner(out: Path) -> Path | None:
    cand = out / "learner.pt"
    return cand if cand.exists() else None


def older_checkpoints(out: Path, current_iter: int, n: int, rng: np.random.Generator) -> tuple[str, ...]:
    ckpts = sorted(out.glob("ckpt_*.pt"))
    pool = [c for c in ckpts if int(re.findall(r"\d+", c.stem)[0]) < current_iter - 1]
    if not pool or n <= 0:
        return ()
    pick = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    return tuple(str(pool[int(i)]) for i in pick)


def main() -> None:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    shard_dir = args.out / "shards"
    log_path = args.out / "log.jsonl"
    best_path = args.out / "latest.pt"
    learner_path = args.out / "learner.pt"
    device = pick_device(args.device)

    train_cfg = TrainConfig(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
        c_v=args.c_v, c_own=args.c_own, value_mix=args.value_mix, ema_decay=args.ema_decay,
    )

    # ---- learner (raw weights) / EMA / optimizer
    start_iter = 0
    best_regret: float | None = None
    resume = args.resume
    if resume == "auto":
        found = find_learner(args.out)
        resume = str(found) if found else None
        if resume is None:
            print("no learner.pt to resume from; starting fresh")
    if resume is not None:
        net, payload = load_checkpoint(resume)
        start_iter = int(payload.get("iteration", -1)) + 1
        net.to(device)
        optimizer = make_optimizer(net, train_cfg)
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        ema = EMA.from_state_dict(net, payload["ema"]) if "ema" in payload and args.ema_decay > 0 else (EMA(net, args.ema_decay) if args.ema_decay > 0 else None)
        best_regret = payload.get("best_regret")
        print(f"resumed {resume} at iteration {start_iter} ({net.num_parameters():,} params) on {device}")
        if not best_path.exists():
            save_checkpoint(best_path, ema.averaged(net).cpu() if ema else net.cpu(), {"iteration": start_iter - 1})
            net.to(device)
    else:
        cfg = NetConfig(
            d_model=args.d_model, n_blocks=args.blocks, n_heads=args.heads, arch=args.arch,
            global_dim=fast.GLOBAL_DIM_V2, categorical_value=not args.scalar_value, ownership=not args.no_ownership,
        )
        net = PerfectNetV2(cfg).to(device)
        optimizer = make_optimizer(net, train_cfg)
        ema = EMA(net, args.ema_decay) if args.ema_decay > 0 else None
        print(f"new PerfectNetV2[{args.arch} d={args.d_model} x{args.blocks}] ({net.num_parameters():,} params) on {device}")
        save_checkpoint(best_path, net.cpu(), {"iteration": -1})
        net.to(device)

    search_cfg = SearchConfig(
        n_simulations=args.sims, algorithm=args.algorithm, max_considered_actions=args.max_considered,
        solver_cards_self=args.solver_cards_self, solver_cards_versus=args.solver_cards_versus,
        solver_node_limit=args.solver_node_limit,
    )
    workers = args.workers if args.workers > 0 else default_workers()
    gate_cfg = GateConfig(
        oracle_n=args.gate_oracle_n, oracle_sims=args.gate_sims, regret_tolerance=args.gate_regret_tolerance,
        arena_games=args.gate_games, arena_sims=args.gate_sims, workers=workers,
        **({"oracle_dir": str(args.oracle_dir)} if args.oracle_dir is not None else {}),
    )
    total_iters = args.total_iterations if args.total_iterations > 0 else start_iter + args.iterations
    rng = np.random.default_rng(args.seed + 17 * start_iter)

    for it in range(start_iter, start_iter + args.iterations):
        t0 = time.time()
        base_seed = args.seed + it * 100_000
        play_cfg = SelfPlayConfig(
            temperature=args.temperature, temperature_cutoff_trick=args.temperature_cutoff,
            cheap_sims=args.cheap_sims, full_fraction=args.full_fraction, record_cheap=not args.no_record_cheap,
            p_self_interest=args.p_self, p_versus=args.p_versus, p_mixed=args.p_mixed, p_passed=args.p_passed,
            weak_checkpoints=older_checkpoints(args.out, it, args.weak_ckpts, rng), games_per_batch=args.games_per_batch,
        )
        best_net, _ = load_checkpoint(best_path)
        print(f"[iter {it}] self-play: {args.games} games, {args.sims}/{args.cheap_sims} sims, {workers} workers, playing {best_path.name}")
        shard, scores = generate_games(
            best_net, args.games, base_seed=base_seed, search_cfg=search_cfg, play_cfg=play_cfg, workers=workers,
        )
        shard["meta"]["iteration"] = it
        shard_path = save_shard(shard_dir / f"iter_{it:04d}.pt", shard)
        t1 = time.time()
        n_rows = int(shard["z"].shape[0])
        n_policy = int((shard["policy_weight"] > 0).sum())
        n_exact = int(shard["exact"].any(1).sum())
        spread = float(np.mean([np.std(s) for s in scores]))
        moons = sum(1 for s in scores if sum(s) == 78)
        tables = shard["meta"].get("tables", [])
        mix = {k: tables.count(k) for k in ("self_interest", "versus", "mixed", "passed")}
        print(f"[iter {it}] saved {n_rows} rows ({n_policy} policy, {n_exact} exact) -> {shard_path.name} "
              f"mix={mix} spread {spread:.2f} moons {moons} ({t1 - t0:.0f}s)")

        # ---- train
        lr = cosine_lr(args.lr, (it - 0) / max(total_iters, 1), min_ratio=args.lr_min_ratio, warmup=args.warmup_frac)
        set_lr(optimizer, lr)
        buffer = ReplayBuffer.from_directory(shard_dir, window=args.replay_window)
        stats = train_on_buffer(net, buffer, train_cfg, optimizer=optimizer, rng=rng, ema=ema, max_steps=args.max_steps)
        t2 = time.time()
        print(f"[iter {it}] train on {len(buffer)} rows @ lr {lr:.2e}: loss={stats['loss']:.4f} policy={stats['policy_loss']:.4f} "
              f"value={stats['value_loss']:.4f} own={stats.get('ownership_loss', 0):.4f} top1={stats['policy_top1']:.3f} "
              f"vmae={stats['value_mae_points_all']:.2f}pts ({t2 - t1:.0f}s)")

        # ---- checkpoints
        extra = {
            "iteration": it, "train_stats": stats, "search_config": search_cfg.to_dict(),
            "play_config": {**asdict(play_cfg), "weak_checkpoints": list(play_cfg.weak_checkpoints)},
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        }
        play_net = ema.averaged(net).cpu() if ema else net.cpu()
        cand_path = args.out / f"ckpt_{it:04d}.pt"
        save_checkpoint(cand_path, play_net, extra)
        net.to(device)
        learner_extra = {**extra, "optimizer": optimizer.state_dict(), "best_regret": best_regret}
        if ema is not None:
            learner_extra["ema"] = ema.state_dict()
        save_checkpoint(learner_path, net, learner_extra)

        # ---- gate
        gate_info: dict = {}
        if args.gate_games <= 0 and args.gate_oracle_n <= 0:
            shutil.copyfile(cand_path, best_path)
            gate_info = {"passed": True, "reason": "gating disabled"}
        else:
            res = gate(cand_path, best_path, gate_cfg, base_seed=base_seed + 777_000, best_regret=best_regret)
            gate_info = res.to_dict()
            if res.passed:
                shutil.copyfile(cand_path, best_path)
                best_regret = res.candidate_regret
            print(f"[iter {it}] gate {'PASS' if res.passed else 'FAIL'}: {res.reason} "
                  f"(regret cand {res.candidate_regret:.3f} best {res.best_regret:.3f}) ({time.time() - t2:.0f}s)")
        with log_path.open("a") as f:
            f.write(json.dumps({
                "iteration": it, "rows": n_rows, "policy_rows": n_policy, "exact_rows": n_exact, "mix": mix,
                "self_play_score_spread": spread, "moons": moons, "lr": lr, "train": stats, "gate": gate_info,
                "seconds": {"self_play": t1 - t0, "train": t2 - t1, "gate": time.time() - t2, "total": time.time() - t0},
            }) + "\n")


if __name__ == "__main__":
    main()
