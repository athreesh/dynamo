# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reads a rollout borrower's ledger into the work one lease produced.

Useful work is finished trajectories only. Tokens in trajectories still
running when the pod was stopped are lost. Every heartbeat and every
trajectory completion records the in-flight count, and the latest one (at
most one second old) is used, so tokens_lost is a lower bound.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ..cycle.machine import StepTimeout
from ..cycle.schema import BorrowerWork


@dataclass
class Lease:
    work: BorrowerWork
    process_start_ns: int | None = None  # wall clock, comparable across pods on one node
    engine_ready_ns: int | None = None
    first_token_ns: int | None = None
    last_trajectory_ns: int | None = None
    last_record_ns: int | None = None

    @property
    def productive_seconds(self):
        """From the first token to the last finished trajectory: later tokens were lost."""
        if self.first_token_ns is None or self.last_trajectory_ns is None:
            return 0.0
        return (self.last_trajectory_ns - self.first_token_ns) / 1e9


def parse(lines):
    lease, in_flight = Lease(BorrowerWork()), 0
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line cut short when the pod was killed
        event, at = record["event"], record["wall_ns"]
        lease.last_record_ns = at
        if event == "process_start":
            lease.process_start_ns = at
        elif event == "engine_ready":
            lease.engine_ready_ns = at
        elif event == "first_token":
            lease.first_token_ns = at
        elif event == "trajectory":
            lease.work.trajectories_completed += 1
            lease.work.tokens_completed += record["tokens"]
            lease.last_trajectory_ns = at
        if "in_flight_tokens" in record:
            in_flight = record["in_flight_tokens"]
    lease.work.tokens_lost = in_flight
    return lease


class LedgerDir:
    """One ledger file per borrower pod, named after the pod."""

    def __init__(self, root, poll_s=0.25, clock=time):
        self.root, self.poll_s, self.clock = Path(root), poll_s, clock

    def path(self, lease):
        return self.root / f"{lease}.jsonl"

    def lease(self, lease):
        path = self.path(lease)
        return parse(path.read_text().splitlines()) if path.exists() else Lease(BorrowerWork())

    def first_token(self, lease, deadline, stop=lambda: False):
        """Wait for the borrower's first token; stop() turning true ends the wait early (a recall)."""
        while self.lease(lease).first_token_ns is None and not stop():
            if self.clock.monotonic() >= deadline:
                raise StepTimeout("borrower produced no token by the deadline")
            self.clock.sleep(self.poll_s)

    def work(self, lease):
        return self.lease(lease).work
