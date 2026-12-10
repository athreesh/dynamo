# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open-loop load over a changing set of replicas.

Requests leave on the trace's schedule whether or not earlier ones have
finished, and go to the replica with the fewest in flight. A request that
arrives when no replica is routable is a miss, not a retry. The lending
back end adds and removes replicas from another thread.
"""

import asyncio
import json
import random
import threading
import time
import urllib.request

from ..cycle.machine import StepTimeout
from . import slo as slo_module

WORDS = "the of and to in is that for it as was with be by on not this are or from at which but have".split()


def prompt(rng, tokens):
    """About one token per word for the tokenizers checked in the runbook."""
    return " ".join(rng.choices(WORDS, k=max(1, tokens)))


async def http_send(session, ip, request, text):
    """Fill request from one streamed completion; any error leaves ok False."""
    body = {"prompt": text, "max_tokens": request.tokens_wanted, "stream": True}
    async with session.post(f"http://{ip}:8000/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: {"):
                continue
            message = json.loads(line[6:])
            if message.get("usage"):
                request.tokens, request.ok = message["usage"]["completion_tokens"], True
            else:
                request.last_s = time.monotonic()
                request.first_s = request.first_s or request.last_s


def http_probe(ip, timeout_s):
    """One short streamed completion, blocking; returns at its first chunk."""
    body = json.dumps({"prompt": "ready?", "max_tokens": 4, "stream": True}).encode()
    request = urllib.request.Request(
        f"http://{ip}:8000/v1/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        for line in response:
            if line.startswith(b"data: {"):
                return
    raise RuntimeError("stream ended without a token")


class Gateway:
    def __init__(self, slo, send, *, capacity_rps, probe=http_probe, seed=0, poll_s=0.25, sink=None):
        """capacity_rps: calibrated requests per second one replica serves within the SLO."""
        self.capacity_rps = capacity_rps
        self.slo, self.send, self.probe, self.poll_s, self.sink = slo, send, probe, poll_s, sink
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.replicas, self.in_flight, self.added_s = {}, {}, {}
        self.requests = []
        self.ended_s = None  # when the schedule ran out; later time is not under load

    # Called by the lending back end.
    def add(self, name, ip):
        with self.lock:
            self.replicas[name], self.added_s[name] = ip, time.monotonic()
            self.in_flight.setdefault(name, 0)

    def remove(self, name):
        with self.lock:
            self.replicas.pop(name, None)

    def wait_drained(self, name, deadline):
        while self.in_flight.get(name, 0) > 0:
            if time.monotonic() >= deadline:
                raise StepTimeout(f"{name} still had requests in flight at the deadline")
            time.sleep(self.poll_s)

    def first_token(self, ip, deadline):
        """A direct request to a replica that is not routed yet."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise StepTimeout("no time left to probe the replica")
        self.probe(ip, remaining)

    def recall_endpoint(self, name, deadline, interval_s=30.0):
        """Monotonic ns at which the first qualifying interval began."""
        while True:
            with self.lock:
                snapshot = list(self.requests)
            covered_s = time.monotonic() if self.ended_s is None else self.ended_s
            # Demand the pool could have carried without this replica over one interval.
            without = (len(self.replicas) - 1) * self.capacity_rps * interval_s
            start_s, _ = slo_module.recall_endpoint(
                snapshot, self.slo, name, self.added_s[name], covered_s, without, interval_s
            )
            if start_s is not None:
                return int(start_s * 1e9)
            if time.monotonic() >= deadline:
                raise StepTimeout(f"no qualifying interval for {name} by the deadline")
            time.sleep(self.poll_s)

    # The load loop.
    def _route(self):
        with self.lock:
            if not self.replicas:
                return None, None
            name = min(self.replicas, key=lambda n: (self.in_flight[n], self.rng.random()))
            self.in_flight[name] += 1
            return name, self.replicas[name]

    async def _one(self, context_tokens, output_tokens):
        name, ip = self._route()
        request = slo_module.Request(time.monotonic(), name, output_tokens)
        with self.lock:
            self.requests.append(request)
        try:
            if name is not None:
                await self.send(ip, request, prompt(self.rng, context_tokens))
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
        self.ended_s = time.monotonic()
        await asyncio.gather(*tasks)
