# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arrival schedules: a trace thinned to the pool, and a rate-controlled block.

Both yield (offset_s, context_tokens, output_tokens) in time order, which is
what the gateway consumes.
"""

import csv
import random

from ..harvest.demand import concurrency


def fits(output_tokens, max_model_len=8192, reserve=64):
    """Whether a request of this output length leaves room for any prompt."""
    return output_tokens <= max_model_len - reserve - 1


def read_lengths(path, max_model_len=8192, reserve=64):
    """(context_tokens, output_tokens) pairs from a headerless two-column CSV.

    Rows whose output alone cannot fit the served context window are left
    out, and counted, before any schedule is built: the output length is
    never shortened. Returns (pairs, excluded).
    """
    with open(path, newline="") as stream:
        rows = [(int(c), int(g)) for c, g in csv.reader(stream)]
    kept = [row for row in rows if fits(row[1], max_model_len, reserve)]
    return kept, len(rows) - len(kept)


def fit(context_tokens, output_tokens, max_model_len=8192, reserve=64):
    """Shorten the context, never the output, so the request fits the window."""
    if not fits(output_tokens, max_model_len, reserve):
        raise ValueError(f"an output of {output_tokens} tokens cannot fit a {max_model_len}-token window")
    return min(context_tokens, max_model_len - output_tokens - reserve), output_tokens


def read_schedule(path):
    """(offset_s, context_tokens, output_tokens) rows from a headerless CSV, in time order."""
    with open(path, newline="") as stream:
        return [(float(t), int(c), int(g)) for t, c, g in csv.reader(stream)]


def thin_to_pool(arrivals, service_s, replicas, capacity_rps, headroom=0.2, seed=0):
    """Thin a trace so that its peak needs replicas / (1 + headroom) replicas.

    arrivals: (offset_s, context_tokens, output_tokens) in time order.
    service_s: seconds each request would occupy a replica slot, as in the
    harvest model. Peak demand is the largest one-second concurrency; one
    replica carries capacity_rps x mean service time requests at once.

    Each arrival gets one fixed random draw and is kept when the draw is
    below the keep probability, so wall-clock ramps and request lengths are
    preserved. The probability is the largest for which the thinned trace's
    own peak fits the target: a proportional guess would overshoot, because
    a random sample's peak sits above its mean. Returns (kept, probability).
    """
    arrivals = list(arrivals)
    if not arrivals:
        return [], 1.0
    rng = random.Random(seed)
    draws = [rng.random() for _ in arrivals]
    target_peak = replicas / (1 + headroom) * capacity_rps * (sum(service_s) / len(service_s))

    def kept_at(keep):
        return [i for i, draw in enumerate(draws) if draw < keep]

    def peak_at(keep):
        kept = kept_at(keep)
        return max(concurrency([arrivals[i][0] for i in kept], [service_s[i] for i in kept])) if kept else 0

    if peak_at(1.0) <= target_peak:
        return arrivals, 1.0
    low, high = 0.0, 1.0
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if peak_at(middle) <= target_peak else (low, middle)
    return [arrivals[i] for i in kept_at(low)], low


class RateBlock:
    """Poisson arrivals at a rate another thread can change while it runs.

    The confirmation cohort uses it to hold a low rate while a GPU is lent
    and to step to a rate that needs the whole pool at the recall trigger.
    """

    def __init__(self, lengths, rate_rps, seed=0):
        self.lengths, self.rate_rps, self.rng = lengths, rate_rps, random.Random(seed)
        self.stopped = False

    def stop(self):
        self.stopped = True

    def __iter__(self):
        offset = 0.0
        while not self.stopped:
            offset += self.rng.expovariate(self.rate_rps)
            yield (offset, *fit(*self.rng.choice(self.lengths)))
