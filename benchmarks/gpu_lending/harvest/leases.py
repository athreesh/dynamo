# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lease accounting and serving availability for a hold-target series."""

import numpy as np


def available(hold, recall_lag_s):
    """GPUs serving at t: a recalled GPU serves only after it has been held
    continuously for recall_lag_s seconds, so this is the trailing minimum."""
    hold = np.asarray(hold)
    out = hold.copy()
    for shift in range(1, recall_lag_s + 1):
        out[shift:] = np.minimum(out[shift:], hold[:-shift])
        out[:shift] = np.minimum(out[:shift], hold[0])
    return out


def lease_runs(hold, gpu_index):
    """(start, length) of each run where GPU gpu_index (1-based) is not held."""
    lent = (np.asarray(hold) < gpu_index).astype(np.int8)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], lent, [0]])))
    return edges[0::2], edges[1::2] - edges[0::2]


def productive_seconds(hold, capacity, overhead_s, min_useful_s):
    """Borrower-productive GPU-seconds and lease count. Each lease loses
    overhead_s (drain plus borrower start) and counts only if at least
    min_useful_s remain."""
    total, leases = 0, 0
    for gpu_index in range(int(np.min(hold)) + 1, capacity + 1):
        _, lengths = lease_runs(hold, gpu_index)
        useful = lengths - overhead_s
        useful = useful[useful >= min_useful_s]
        total += int(useful.sum())
        leases += len(useful)
    return total, leases


def summarize(demand_gpus, hold, capacity, recall_lag_s, overhead_s, min_useful_s):
    demand_gpus = np.asarray(demand_gpus, dtype=float)
    hold = np.asarray(hold)
    short = np.maximum(0.0, demand_gpus - available(hold, recall_lag_s))
    productive, leases = productive_seconds(hold, capacity, overhead_s, min_useful_s)
    seconds = len(hold)
    return {
        "harvest": productive / (capacity * seconds),
        "raw_lent": float((capacity - hold).mean() / capacity),
        "leases_per_gpu_day": leases / capacity / (seconds / 86400),
        "short_time": float((short > 0).mean()),
        "shortfall": float(short.sum() / demand_gpus.sum()),
    }
