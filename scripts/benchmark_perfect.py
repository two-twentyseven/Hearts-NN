#!/usr/bin/env python3
"""Score a perfect-information checkpoint on the solved spots.

One forward pass each. The other seats in these spots hand the acting player
as many points as they can, and the listed card is the one that holds the
acting player's score to the minimum.

  python scripts/benchmark_perfect.py artifacts/perfect/latest.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.evaluate import evaluate_net
from hearts.perfect.model import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="perfect-information checkpoint (.pt)")
    args = parser.parse_args()
    net, payload = load_checkpoint(args.checkpoint)
    report = evaluate_net(net)
    iteration = payload.get("iteration")
    header = args.checkpoint.name if iteration is None else f"{args.checkpoint.name}  (iteration {iteration})"
    print(header)
    print(report.format())


if __name__ == "__main__":
    main()
