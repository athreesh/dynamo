# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU-free back end and clock for tests and dry runs."""

from . import schema as s
from .machine import LEND_STEPS, RECALL_STEPS, StepTimeout


class FakeClock:
    def __init__(self):
        self.now_ns = 0

    def wall_ns(self):
        return 1_700_000_000_000_000_000 + self.now_ns

    def monotonic_ns(self):
        return self.now_ns

    def sleep(self, seconds):
        self.now_ns += int(seconds * 1e9)


class FakeBackend:
    """Each step takes delays[step] seconds of fake time. A step listed in
    fail raises; a step that would cross its deadline raises StepTimeout.
    The recall endpoint interval starts after its delay and takes confirm_s
    more to verify; the step returns the interval start."""

    mechanism = "fake"

    def __init__(self, clock, delays=None, fail=(), tokens_per_s=100, confirm_s=30.0):
        self.clock, self.delays, self.fail = clock, delays or {}, set(fail)
        self.tokens_per_s, self.confirm_s = tokens_per_s, confirm_s
        self.calls, self.cleaned = [], False
        self._borrower_started_ns = None
        for method, _ in LEND_STEPS + RECALL_STEPS:
            setattr(self, method, self._step(method))

    def _step(self, method):
        def step(deadline):
            self.calls.append(method)
            if method in self.fail:
                raise RuntimeError(f"injected failure in {method}")
            delay = self.delays.get(method, 1.0)
            if method == "wait_recall_endpoint":
                start_ns = self.clock.monotonic_ns() + int(delay * 1e9)
                delay += self.confirm_s
            if self.clock.monotonic_ns() / 1e9 + delay > deadline:
                self.clock.sleep(max(0.0, deadline - self.clock.monotonic_ns() / 1e9))
                raise StepTimeout(f"{method} exceeded its deadline")
            self.clock.sleep(delay)
            if method == "wait_recall_endpoint":
                return start_ns
            if method == "borrower_first_token":
                self._borrower_started_ns = self.clock.monotonic_ns()
            if method == "stop_borrower":
                worked = (self.clock.monotonic_ns() - self._borrower_started_ns) / 1e9 - delay
                tokens = int(worked * self.tokens_per_s)
                return s.BorrowerWork(tokens // 1000, tokens - tokens % 1000, tokens % 1000)
            return None

        return step

    def identity(self):
        return {"gpu_uuid": "GPU-fake", "serving_pod_uid": "s-1", "borrower_pod_uid": "b-1"}

    def cleanup(self):
        self.cleaned = True
