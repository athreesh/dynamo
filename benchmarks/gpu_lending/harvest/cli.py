# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Harvest table from a request trace.

    python -m benchmarks.gpu_lending.harvest.cli TRACE.csv --gpus 128

The trace needs a start-time column (seconds or ISO timestamps), a prompt
token column and an output token column.
"""

import argparse
import json

import numpy as np
import pandas as pd

from .controller import hold_series
from .demand import concurrency, scale_to_pool, service_seconds
from .leases import summarize


def load_demand(path, time_col, prompt_col, output_col):
    frame = pd.read_csv(path, usecols=[time_col, prompt_col, output_col])
    if pd.api.types.is_numeric_dtype(frame[time_col]):
        start = frame[time_col].to_numpy(dtype=float)
    else:
        stamps = pd.to_datetime(frame[time_col], format="ISO8601", utc=True)
        start = (stamps - stamps.min()).dt.total_seconds().to_numpy()
    start = start - start.min()
    return concurrency(start, service_seconds(frame[prompt_col], frame[output_col]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("trace")
    parser.add_argument("--time-col", default="TIMESTAMP")
    parser.add_argument("--prompt-col", default="ContextTokens")
    parser.add_argument("--output-col", default="GeneratedTokens")
    parser.add_argument("--gpus", type=int, default=128)
    parser.add_argument("--headroom", type=float, default=0.2)
    parser.add_argument("--margin", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    parser.add_argument("--recall-s", type=int, nargs="+", default=[5, 20, 60, 120, 300])
    parser.add_argument("--detect-s", type=int, default=5)
    parser.add_argument("--window-s", type=int, default=300)
    parser.add_argument("--drain-s", type=int, default=30)
    parser.add_argument("--borrower-start-s", type=int, default=120)
    parser.add_argument("--min-useful-s", type=int, default=60)
    args = parser.parse_args(argv)

    conc = load_demand(args.trace, args.time_col, args.prompt_col, args.output_col)
    demand = scale_to_pool(conc, args.gpus, args.headroom)
    overhead = args.drain_s + args.borrower_start_s
    for margin in args.margin:
        hold = np.array(hold_series(demand, args.gpus, margin, args.window_s))
        for recall in args.recall_s:
            row = summarize(demand, hold, args.gpus, recall + args.detect_s, overhead, args.min_useful_s)
            print(json.dumps({"margin": margin, "recall_s": recall, **{k: round(v, 5) for k, v in row.items()}}))


if __name__ == "__main__":
    main()
