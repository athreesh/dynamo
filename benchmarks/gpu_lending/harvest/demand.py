# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-second serving demand from a request trace."""

import numpy as np

PREFILL_TPS = 5000.0  # prompt tokens per second
DECODE_TPS = 40.0  # output tokens per second, per stream


def service_seconds(prompt_tokens, output_tokens, prefill_tps=PREFILL_TPS, decode_tps=DECODE_TPS):
    return np.asarray(prompt_tokens) / prefill_tps + np.asarray(output_tokens) / decode_tps


def concurrency(start_s, duration_s, horizon_s=None):
    """Requests overlapping each half-open second [t, t+1).

    A request active over [start, end) is counted in bins floor(start) up to
    ceil(end) - 1, and in at least one bin. Requests running past the horizon
    are counted up to it; the default horizon is the last arrival second, so
    tails after the trace ends are dropped.
    """
    # Times are rounded to the microsecond first, so float error from large
    # timestamps cannot push an end that falls on a boundary into the next bin.
    start_s = np.round(np.asarray(start_s, dtype=float), 6)
    end_s = np.round(start_s + np.asarray(duration_s, dtype=float), 6)
    first = np.floor(start_s).astype(np.int64)
    last = np.maximum(np.ceil(end_s).astype(np.int64), first + 1)
    if horizon_s is None:
        horizon_s = int(first.max()) + 1
    delta = np.zeros(max(int(last.max()), horizon_s) + 1, dtype=np.int64)
    np.add.at(delta, first, 1)
    np.add.at(delta, last, -1)
    return np.cumsum(delta)[:horizon_s]


def scale_to_pool(conc, gpus, headroom):
    """GPUs needed per second when the trace peak maps to gpus / (1 + headroom)."""
    conc = np.asarray(conc, dtype=float)
    return conc / conc.max() * (gpus / (1.0 + headroom))
