# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open-loop load over a changing set of replicas.

Requests leave on schedule whether or not earlier ones have finished, and go
to the replica with the fewest in flight. With no routable replica a request
is a miss, not a retry. The lending back end changes the set from another thread.
"""

import asyncio
import bisect
import random
import threading
import time

from ..cycle.machine import StepTimeout
from . import slo as slo_module

class Gateway:
    def __init__(self, slo, send, *, capacity_rps, probe, seed=0, poll_s=0.25, sink=None):
        """capacity_rps: calibrated requests per second one replica serves within the SLO.
        send(ip, request, context_tokens) streams one completion; probe(ip, timeout_s) blocks to a first token."""
        self.slo, self.send, self.probe, self.poll_s, self.sink = slo, send, probe, poll_s, sink
        self.capacity_rps, self.sizes = capacity_rps, [(0.0, 0)]  # sizes: (monotonic s, routable replicas)
        self.rng, self.lock = random.Random(seed), threading.Lock()
        self.replicas, self.in_flight, self.added_s, self.requests = {}, {}, {}, []
        self.ended_s = None  # when the schedule ran out; later time is not under load

    def add(self, name, ip):
        with self.lock:
            self.replicas[name], self.added_s[name] = ip, time.monotonic()
            self.in_flight.setdefault(name, 0)
            self.sizes.append((time.monotonic(), len(self.replicas)))

    def remove(self, name):
        with self.lock:
            self.replicas.pop(name, None)
            self.sizes.append((time.monotonic(), len(self.replicas)))

    def servable_without_one(self, start_s, end_s):
        """Requests the pool could serve in [start_s, end_s) with one replica fewer,
        using the largest pool routable at any moment of that interval."""
        before = [n for t, n in self.sizes if t <= start_s][-1]
        largest = max([before] + [n for t, n in self.sizes if start_s < t < end_s])
        return (largest - 1) * self.capacity_rps * (end_s - start_s)

    def wait_drained(self, name, deadline):
        while self.in_flight.get(name, 0) > 0:
            if time.monotonic() >= deadline:
                raise StepTimeout(f"{name} still had requests in flight at the deadline")
            time.sleep(self.poll_s)

    def first_token(self, ip, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise StepTimeout("no time left to probe the replica")
        self.probe(ip, remaining)

    def recall_endpoint(self, name, deadline, interval_s=30.0):
        """Monotonic ns at which the first qualifying interval began."""
        resume_s = self.added_s[name]
        while True:
            with self.lock:  # only the requests sent since the first candidate still open
                recent = self.requests[bisect.bisect_left(self.requests, resume_s, key=lambda r: r.send_s) :]
                covered_s = time.monotonic() if self.ended_s is None else self.ended_s
            start_s, resume_s = slo_module.recall_endpoint(
                recent, self.slo, name, resume_s, covered_s, self.servable_without_one, interval_s
            )
            if start_s is not None:
                return int(start_s * 1e9)
            if time.monotonic() >= deadline:
                raise StepTimeout(f"no qualifying interval for {name} by the deadline")
            time.sleep(self.poll_s)

    def _admit(self, output_tokens):
        """Route, stamp and record a request in one step under the lock, so a
        recall poll never sees a coverage time newer than its request list."""
        with self.lock:
            name = None
            if self.replicas:
                name = min(self.replicas, key=lambda n: (self.in_flight[n], self.rng.random()))
                self.in_flight[name] += 1
            request = slo_module.Request(time.monotonic(), name, output_tokens)
            self.requests.append(request)
            return request, name, self.replicas.get(name)

    async def _one(self, context_tokens, output_tokens):
        request, name, ip = self._admit(output_tokens)
        try:
            if name is not None:
                await self.send(ip, request, context_tokens)
        except Exception:  # noqa: BLE001 - a failed request is a recorded miss
            request.ok = False
        finally:
            request.done = True
            if name is not None:
                with self.lock:
                    self.in_flight[name] -= 1
            if self.sink:
                self.sink(request)

    async def run(self, schedule):
        """schedule: (offset_s, context_tokens, output_tokens) in time order."""
        start, tasks, self.ended_s = time.monotonic(), [], None
        for offset_s, context_tokens, output_tokens in schedule:
            delay = start + offset_s - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(self._one(context_tokens, output_tokens)))
        with self.lock:
            self.ended_s = time.monotonic()
        await asyncio.gather(*tasks)
