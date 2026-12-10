# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs one lend/borrow/recall cycle against a back end and times each phase."""

import time
from typing import Protocol

from . import schema as s


class StepTimeout(Exception):
    pass


class Backend(Protocol):
    """Each step blocks until its phase is reached, or raises. A step given a
    deadline (monotonic seconds) raises StepTimeout when it passes."""

    mechanism: str

    def drain_serving(self, deadline): ...
    def release_serving(self, deadline): ...
    def start_borrower(self, deadline): ...
    def borrower_first_token(self, deadline): ...
    def stop_borrower(self, deadline) -> s.BorrowerWork: ...
    def wait_device_released(self, deadline): ...
    def start_serving(self, deadline): ...
    def wait_engine_ready(self, deadline): ...
    def first_token(self, deadline): ...
    def wait_recall_endpoint(self, deadline) -> int: ...  # monotonic ns of the interval start
    def identity(self) -> dict[str, str]: ...
    def cleanup(self): ...


class Clock:
    def wall_ns(self):
        return time.time_ns()

    def monotonic_ns(self):
        return time.monotonic_ns()

    def sleep(self, seconds):
        time.sleep(seconds)


LEND_STEPS = (
    ("drain_serving", s.SERVING_DRAINED),
    ("release_serving", s.SERVING_RELEASED),
    ("start_borrower", s.BORROWER_STARTED),
    ("borrower_first_token", s.BORROWER_FIRST_TOKEN),
)
RECALL_STEPS = (
    ("stop_borrower", s.BORROWER_STOPPED),
    ("wait_device_released", s.DEVICE_RELEASED),
    ("start_serving", s.SERVING_STARTED),
    ("wait_engine_ready", s.ENGINE_READY),
    ("first_token", s.FIRST_TOKEN),
    ("wait_recall_endpoint", s.RECALL_ENDPOINT),
)


def run_cycle(
    backend, cycle_id, *, lease_s, lend_timeout_s=900.0, recall_timeout_s=300.0, confirm_s=30.0, clock=None
):
    """Lend, let the borrower work for lease_s, then recall.

    The recall endpoint is the start of the first qualifying interval, which
    the back end reports once it has verified the whole interval. A recall
    whose endpoint is later than recall_timeout_s after the trigger is a
    timeout; the back end gets confirm_s beyond that to finish verifying an
    interval that started in time. Any exception in a step is a failure.
    Both are recorded, never raised, and cleanup always runs.
    """
    clock = clock or Clock()
    result = s.CycleResult(cycle_id=cycle_id, mechanism=backend.mechanism)

    def mark(phase, observed_ns=None):
        now = clock.monotonic_ns()
        observed_ns = now if observed_ns is None else observed_ns
        result.marks.append(s.Mark(phase, clock.wall_ns() - (now - observed_ns), observed_ns))

    def run(steps, timeout_s):
        deadline = clock.monotonic_ns() / 1e9 + timeout_s
        for method, phase in steps:
            observed_ns = None
            try:
                if phase == s.RECALL_ENDPOINT:
                    observed_ns = getattr(backend, method)(deadline + confirm_s)
                    value, reached = None, observed_ns / 1e9
                else:
                    value = getattr(backend, method)(deadline)
                    reached = clock.monotonic_ns() / 1e9
                if reached > deadline:
                    raise StepTimeout(f"{phase} reached after the deadline")
            except StepTimeout as error:
                result.outcome, result.failed_phase, result.error = s.TIMEOUT, phase, str(error)
                return False
            except Exception as error:  # noqa: BLE001 - every failure is a recorded outcome
                result.outcome, result.failed_phase = s.FAILED, phase
                result.error = f"{type(error).__name__}: {error}"
                return False
            if isinstance(value, s.BorrowerWork):
                result.work = value
            mark(phase, observed_ns)
        return True

    try:
        mark(s.LEND_TRIGGER)
        if run(LEND_STEPS, lend_timeout_s):
            clock.sleep(lease_s)
            mark(s.RECALL_TRIGGER)
            run(RECALL_STEPS, recall_timeout_s)
        result.identity = backend.identity()
        # Work is collected after the recall steps, so a slow or failing
        # ledger read can never delay the serving pod or fail the recall.
        collect = getattr(backend, "collect_work", None)
        if collect is not None:
            try:
                result.work = collect() or result.work
            except Exception as error:  # noqa: BLE001
                result.work_error = f"{type(error).__name__}: {error}"
    finally:
        try:
            backend.cleanup()
        except Exception as error:  # noqa: BLE001
            result.cleanup_error = f"{type(error).__name__}: {error}"
    return result
