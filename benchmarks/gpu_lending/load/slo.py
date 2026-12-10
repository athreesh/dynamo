# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-level SLO, interval attainment, and the recall endpoint.

Times are seconds on one clock. A request belongs to the interval it was sent in.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Slo:
    ttft_s: float
    tpot_s: float  # seconds per output token after the first
    target: float  # pool attainment an interval must reach, e.g. 0.99
    slack_s: float = 0.0  # fixed allowance on generation time, so one stall cannot fail a three-token reply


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
        return self.last_s - self.first_s <= slo.slack_s + (self.tokens - 1) * slo.tpot_s


def attainment(requests, slo):
    """Share of a list of requests that met the SLO; None for an empty list."""
    return sum(r.meets(slo) for r in requests) / len(requests) if requests else None


def recall_endpoint(requests, slo, replica, not_before_s, covered_s, min_requests, interval_s=30.0):
    """Start of the first interval in which the returned replica did its job.

    requests must be in send order. An interval qualifies when it opens with
    a request routed to the replica, it holds more than
    min_requests(start_s, end_s) requests (the most the pool, as it stood
    during that interval, could serve within the SLO without that replica, so
    the load needed it), every request routed to the replica met the SLO, and
    the whole pool reached the SLO target. covered_s is how far the load has
    run: an interval is judged only once it has fully elapsed under load, so
    a request not yet sent can still disqualify it.

    Returns (start_s, resume_s): start_s is None until an interval qualifies;
    resume_s is where the next call may start (pass it as not_before_s with
    only the requests sent since), because all before it is rejected for good.
    """
    end = 0
    for index, candidate in enumerate(requests):
        if candidate.replica != replica or candidate.send_s < not_before_s:
            continue
        limit_s = candidate.send_s + interval_s
        end = max(end, index)
        while end < len(requests) and requests[end].send_s < limit_s:
            end += 1
        inside = requests[index:end]
        if any(r.done and r.replica == replica and not r.meets(slo) for r in inside):
            continue  # already disqualified, whatever is still in flight
        if limit_s > covered_s or not all(r.done for r in inside):
            return None, candidate.send_s
        if len(inside) > min_requests(candidate.send_s, limit_s) and attainment(inside, slo) >= slo.target:
            return candidate.send_s, candidate.send_s
    return None, max(not_before_s, covered_s - interval_s) if requests else not_before_s
