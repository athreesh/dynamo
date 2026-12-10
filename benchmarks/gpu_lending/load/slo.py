# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-level SLO, interval attainment, and the recall endpoint.

Times are seconds on one clock. A request belongs to the interval in which it
was sent, so an interval can be judged only once its requests have finished.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Slo:
    ttft_s: float
    tpot_s: float  # mean seconds per output token after the first
    target: float  # pool attainment an interval must reach, e.g. 0.99


@dataclass
class Request:
    send_s: float
    replica: str | None  # None when no replica was available to route to
    tokens_wanted: int
    ok: bool = False
    first_s: float | None = None
    last_s: float | None = None
    tokens: int = 0
    done: bool = False  # finished, whether it succeeded or failed

    def meets(self, slo):
        if not self.ok or self.first_s is None or self.tokens != self.tokens_wanted:
            return False
        if self.first_s - self.send_s > slo.ttft_s:
            return False
        return self.last_s - self.first_s <= (self.tokens - 1) * slo.tpot_s


def attainment(requests, slo):
    """Share of requests that met the SLO; None for an empty set."""
    requests = list(requests)
    if not requests:
        return None
    return sum(r.meets(slo) for r in requests) / len(requests)


def window(requests, start_s, end_s):
    return [r for r in requests if start_s <= r.send_s < end_s]


def recall_endpoint(requests, slo, replica, not_before_s, covered_s, interval_s=30.0):
    """Start of the first interval in which the returned replica did its job.

    An interval qualifies when it opens with a request routed to the replica
    (so load needed it), every request routed to it in the interval succeeded
    within the SLO, and the whole pool reached the SLO target. covered_s is
    how far the load has run: an interval is judged only once it has fully
    elapsed under load, so a request not yet sent can still disqualify it.
    Returns (start_s, None) for the first qualifying interval, (None,
    "pending") when an earlier candidate cannot be judged yet, and (None,
    "none") when no candidate qualifies.
    """
    requests = sorted(requests, key=lambda r: r.send_s)
    for candidate in requests:
        if candidate.replica != replica or candidate.send_s < not_before_s:
            continue
        inside = window(requests, candidate.send_s, candidate.send_s + interval_s)
        mine = [r for r in inside if r.replica == replica]
        if any(r.done and not r.meets(slo) for r in mine):
            continue  # already disqualified, whatever is still in flight
        if candidate.send_s + interval_s > covered_s or not all(r.done for r in inside):
            return None, "pending"
        if attainment(inside, slo) >= slo.target:
            return candidate.send_s, None
    return None, "none"


def paired_loss_bound(control, treatment, confidence=0.95):
    """One-sided upper bound on mean attainment lost (control - treatment).

    Windows are paired; the bound is the Student-t upper limit on the mean
    difference. With one pair there is no bound.
    """
    from scipy import stats

    losses = [c - t for c, t in zip(control, treatment, strict=True)]
    n = len(losses)
    mean = sum(losses) / n
    if n < 2:
        return mean, math.inf
    sd = math.sqrt(sum((x - mean) ** 2 for x in losses) / (n - 1))
    return mean, mean + stats.t.ppf(confidence, n - 1) * sd / math.sqrt(n)
