# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the rollout pacing sweep and write its report.

    python -m dynamo.planner.sim.rollout_pacing --sweep --out /tmp/rollout-pacing
    python -m dynamo.planner.sim.rollout_pacing --sweep --quick --out /tmp/rp-quick
    python -m dynamo.planner.sim.rollout_pacing --report --out /tmp/rollout-pacing
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import report, sweep


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m dynamo.planner.sim.rollout_pacing")
    p.add_argument(
        "--sweep", action="store_true", help="run (or resume) the sweep, then report"
    )
    p.add_argument("--report", action="store_true", help="only aggregate existing runs")
    p.add_argument(
        "--quick", action="store_true", help="one-shape grid for smoke tests"
    )
    p.add_argument("--out", type=Path, default=Path("rollout-pacing-out"))
    p.add_argument(
        "--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) // 2))
    )
    args = p.parse_args(argv)
    if not (args.sweep or args.report):
        p.error("pass --sweep or --report")
    if args.sweep:
        sweep.run(sweep.QUICK if args.quick else sweep.FULL, args.out, args.workers)
    paths = report.write(args.out)
    for name, path in paths.items():
        print(f"{name}: {path}")
    print(
        report.summary(
            report.verdicts(report.aggregate(report.load_runs(args.out)))
        ).to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
