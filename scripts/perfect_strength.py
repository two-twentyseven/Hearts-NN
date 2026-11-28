#!/usr/bin/env python3
"""Measure a perfect-information checkpoint against exact solutions.

Builds (or loads) seeded position banks with k cards per hand, solves each
position exactly for three views of the acting seat (self_interest, defend,
attack), then scores the raw policy and search at several simulation counts by
optimal-move rate, regret in points, value error, and search monotonicity.
Optionally plays arena matches as well.

Examples
  python scripts/perfect_strength.py --ckpt artifacts/perfect/ckpt_0039.pt \
      --sims 50 200 800 --out artifacts/perfect/strength/report.json

  python scripts/perfect_strength.py --ckpt artifacts/perfect/latest.pt --banks 4 5 6 7 --n 400
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

from hearts.perfect.strength import (
    DEFAULT_ORACLE_DIR,
    StrengthReport,
    StrengthSpec,
    default_workers,
    evaluate_bank,
    load_or_build_bank,
    monotonic_in_search,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--banks", type=int, nargs="+", default=[4, 5, 6, 7], help="cards per hand")
    p.add_argument("--n", type=int, default=400, help="positions per bank")
    p.add_argument("--bank-seed", type=int, default=2026)
    p.add_argument("--oracle-dir", type=Path, default=DEFAULT_ORACLE_DIR)
    p.add_argument("--sims", type=int, nargs="*", default=[50, 200, 800])
    p.add_argument("--no-policy", action="store_true", help="skip the raw-policy agent")
    p.add_argument("--option", action="append", default=[], help="search option key=value (repeatable)")
    p.add_argument("--views", nargs="+", default=["self_interest", "defend", "attack"])
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--arena-games", type=int, default=0, help="also play this many hold rounds vs random and vs human")
    p.add_argument("--arena-sims", type=int, default=200)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def _parse_options(items: list[str]) -> tuple[tuple[str, object], ...]:
    out = []
    for item in items:
        k, v = item.split("=", 1)
        try:
            val: object = int(v)
        except ValueError:
            try:
                val = float(v)
            except ValueError:
                val = {"true": True, "false": False}.get(v.lower(), v)
        out.append((k, val))
    return tuple(out)


def main() -> None:
    args = parse_args()
    workers = args.workers if args.workers > 0 else default_workers()
    options = _parse_options(args.option)
    specs = []
    if not args.no_policy:
        specs.append(StrengthSpec("policy", args.ckpt))
    for s in args.sims:
        specs.append(StrengthSpec("mcts", args.ckpt, s, options))

    banks = []
    for k in args.banks:
        t0 = time.time()
        bank = load_or_build_bank(k, args.n, args.bank_seed, directory=args.oracle_dir, workers=workers, progress=True)
        print(f"bank k={k}: {len(bank.positions)} oracle entries ({time.time() - t0:.0f}s, solve {bank.solve_seconds:.0f}s)")
        banks.append(bank)

    metrics = []
    for bank in banks:
        for spec in specs:
            t0 = time.time()
            ms = evaluate_bank(spec, bank, views=tuple(args.views), workers=workers)
            metrics.extend(ms)
            for m in ms:
                print(m.row(), flush=True)
            print(f"  ({spec.label} on {bank.label}: {time.time() - t0:.0f}s)", flush=True)

    violations = monotonic_in_search(metrics)
    if violations:
        print("search monotonicity violations:")
        for v in violations:
            print("  " + v)
    else:
        print("search monotonicity: ok")

    arena = []
    if args.arena_games > 0:
        from hearts.perfect.arena import AgentSpec, run_match

        me = AgentSpec(kind="mcts", checkpoint=args.ckpt, sims=args.arena_sims)
        for opp in (AgentSpec(kind="random"), AgentSpec(kind="human")):
            t0 = time.time()
            stats = run_match(me, opp, args.arena_games, seats_a_per_game=1, base_seed=777, workers=workers)
            row = {
                "a": me.label, "b": opp.label, "n": stats.n_games, "mean_a": stats.mean_a, "mean_b": stats.mean_b,
                "diff": stats.diff, "ci95": stats.diff_ci95, "a_lowest_rate": stats.a_lowest_rate,
                "a_moons": stats.a_moons, "b_moons": stats.b_moons, "seconds": time.time() - t0,
            }
            arena.append(row)
            print(f"arena {me.label} vs {opp.label}: A {stats.mean_a:.2f} B {stats.mean_b:.2f} "
                  f"gap {stats.diff:+.2f} +/- {stats.diff_ci95:.2f}, lowest {100 * stats.a_lowest_rate:.1f}% ({row['seconds']:.0f}s)")

    report = StrengthReport(
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        banks=[{"k": b.cards_per_hand, "n": b.n, "seed": b.seed, "solve_seconds": b.solve_seconds} for b in banks],
        metrics=metrics,
        arena=arena,
        notes={"ckpt": args.ckpt, "search": args.search, "options": dict(options), "monotonicity_violations": violations},
    )
    if args.out is not None:
        print(f"wrote {report.save(args.out)}")


if __name__ == "__main__":
    main()
