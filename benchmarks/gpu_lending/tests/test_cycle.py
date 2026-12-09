# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from benchmarks.gpu_lending.cycle import schema as s
from benchmarks.gpu_lending.cycle.fake import FakeBackend, FakeClock
from benchmarks.gpu_lending.cycle.machine import run_cycle


def cycle(delays=None, fail=(), lease_s=60, **kwargs):
    clock = FakeClock()
    backend = FakeBackend(clock, delays, fail)
    return run_cycle(backend, "c1", lease_s=lease_s, clock=clock, **kwargs), backend


def test_clean_cycle_marks_every_phase_in_order():
    result, backend = cycle()
    assert result.outcome == s.OK and backend.cleaned
    assert [m.phase for m in result.marks] == list(s.PHASES)
    assert result.identity["gpu_uuid"] == "GPU-fake"


def test_recall_seconds_runs_from_trigger_to_endpoint():
    delays = {"stop_borrower": 2, "wait_device_released": 3, "start_serving": 5,
              "wait_engine_ready": 7, "first_token": 0.5, "wait_recall_endpoint": 30}
    result, _ = cycle(delays)
    assert result.recall_seconds == 47.5
    assert result.phase_budget() == {
        s.BORROWER_STOPPED: 2.0, s.DEVICE_RELEASED: 3.0, s.SERVING_STARTED: 5.0,
        s.ENGINE_READY: 7.0, s.FIRST_TOKEN: 0.5, s.RECALL_ENDPOINT: 30.0,
    }


def test_endpoint_is_interval_start_even_when_confirmed_after_the_deadline():
    result, _ = cycle({"wait_recall_endpoint": 40}, recall_timeout_s=60)  # starts at 45 s, confirmed at 75 s
    assert result.outcome == s.OK and result.recall_seconds == 45.0
    endpoint = result.marks[-1]
    assert endpoint.wall_ns - result.marks[-2].wall_ns == 40_000_000_000


def test_interval_starting_after_the_deadline_is_a_timeout():
    result, _ = cycle({"wait_recall_endpoint": 56}, recall_timeout_s=60)  # starts at 61 s
    assert result.outcome == s.TIMEOUT and result.failed_phase == s.RECALL_ENDPOINT
    assert result.recall_seconds is None


def test_borrower_work_counts_only_the_lease():
    result, _ = cycle(lease_s=60)
    assert result.work == s.BorrowerWork(trajectories_completed=6, tokens_completed=6000, tokens_lost=0)


def test_slow_recall_is_a_timeout_not_a_recall_time():
    result, backend = cycle({"wait_engine_ready": 400}, recall_timeout_s=300)
    assert result.outcome == s.TIMEOUT and result.failed_phase == s.ENGINE_READY
    assert result.recall_seconds is None and backend.cleaned
    assert "first_token" not in backend.calls


def test_step_failure_is_recorded_and_cleanup_runs():
    result, backend = cycle(fail=["wait_device_released"])
    assert result.outcome == s.FAILED and result.failed_phase == s.DEVICE_RELEASED
    assert "injected failure" in result.error and backend.cleaned
    assert result.marks[-1].phase == s.BORROWER_STOPPED


def test_lend_failure_never_triggers_recall():
    result, backend = cycle(fail=["start_borrower"])
    assert result.outcome == s.FAILED and result.at(s.RECALL_TRIGGER) is None
    assert "stop_borrower" not in backend.calls and backend.cleaned


def test_cleanup_error_does_not_hide_the_outcome():
    clock = FakeClock()
    backend = FakeBackend(clock)
    backend.cleanup = lambda: (_ for _ in ()).throw(OSError("pod stuck"))
    result = run_cycle(backend, "c1", lease_s=1, clock=clock)
    assert result.outcome == s.OK and result.cleanup_error == "OSError: pod stuck"


def test_json_round_trip():
    result, _ = cycle()
    assert s.CycleResult.from_json(result.to_json()) == result
