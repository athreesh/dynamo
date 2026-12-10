# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin a week-long request trace to the pool once, then cut fixed windows.

The rule of `load.schedule.thin_to_pool`, on arrays because the trace has tens of millions
of rows. Writes window<N>.csv (offset_s, context_tokens, output_tokens) and windows.json.
"""

import argparse
import json

import numpy as np
import pandas as pd

from ..harvest.demand import concurrency
from ..load.schedule import fit, fits


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", help="CSV with TIMESTAMP, ContextTokens, GeneratedTokens")
    p.add_argument("--out", required=True)
    p.add_argument("--capacity-rps", type=float, required=True, help="calibrated req/s per replica")
    p.add_argument("--service", type=float, nargs=2, required=True, help="seconds = A + B x output tokens, at capacity")
    p.add_argument("--replicas", type=int, default=8)
    p.add_argument("--headroom", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--starts-h", type=float, nargs="+", default=[24, 53, 82, 111, 140], help="hours after day 0, 00:00 UTC")
    p.add_argument("--window-h", type=float, default=4.0)
    a = p.parse_args(argv)
    frame = pd.read_csv(a.trace)
    stamps = pd.to_datetime(frame["TIMESTAMP"], format="ISO8601", utc=True)
    t = (stamps - stamps.iloc[0]).dt.total_seconds().to_numpy()
    day0_s = (stamps.iloc[0].normalize() - stamps.iloc[0]).total_seconds()
    out, context = frame["GeneratedTokens"].to_numpy(), frame["ContextTokens"].to_numpy()
    service = a.service[0] + a.service[1] * out
    draws = np.random.default_rng(a.seed).random(len(t))
    target = a.replicas / (1 + a.headroom) * a.capacity_rps * service.mean()
    low, high = 0.0, 1.0
    for _ in range(30):
        middle = (low + high) / 2
        kept = draws < middle
        peak = concurrency(t[kept], service[kept]).max() if kept.any() else 0
        low, high = (middle, high) if peak <= target else (low, middle)
    kept, windows = (draws < low) & fits(out), []
    for number, start_h in enumerate(a.starts_h, 1):
        start = day0_s + start_h * 3600
        rows = kept & (t >= start) & (t < start + a.window_h * 3600)
        lines = [(round(float(x - start), 4), *fit(int(c), int(g))) for x, c, g in zip(t[rows], context[rows], out[rows])]
        pd.DataFrame(lines).to_csv(f"{a.out}/window{number}.csv", header=False, index=False)
        windows.append({"window": number, "start_h": start_h, "requests": len(lines)})
    with open(f"{a.out}/windows.json", "w") as stream:
        json.dump({"keep": low, "target_peak": target, "seed": a.seed, "windows": windows}, stream, indent=1)


if __name__ == "__main__":
    main()
