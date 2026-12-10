# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import types

import pytest

from benchmarks.gpu_lending.cycle import schema as s
from benchmarks.gpu_lending.harvest.controller import HoldController
from benchmarks.gpu_lending.runner import windows
from benchmarks.gpu_lending.tests.test_cohort import slot as make_backend
from benchmarks.gpu_lending.tests.test_backend import Clock


class InstantThread:
    """Runs the cycle inline, so a tick's effects are visible when it returns."""

    def __init__(self, target):
        self.target = target

    def start(self):
        self.target()

    def join(self):
        pass


@pytest.fixture
def loop(tmp_path, monkeypatch):
    monkeypatch.setattr(windows.threading, "Thread", InstantThread)
    clock, load = Clock(), types.SimpleNamespace(rate_rps=0.0)
    slots = [windows.Slot(make_backend(clock, load, n)) for n in range(4)]
    gateway = types.SimpleNamespace(in_flight={"a": 0})
    for item in slots:
        item.backend.gateway.in_flight = gateway.in_flight

    def build(lending=True):
        return windows.LendingLoop(
            slots, gateway, HoldController(capacity=4, margin=0.1, window_s=3), slots_per_replica=10,
            out_dir=str(tmp_path), lending=lending, max_lease_s=120, cycle_clock=clock,
        )  # fmt: skip

    return build, gateway, slots, tmp_path


def records(path, name):
    return [r for r in map(json.loads, (path / name).read_text().splitlines()) if "recovery" not in r]


def test_controller_lends_idle_slots_and_keeps_what_demand_needs(loop):
    build, gateway, slots, out = loop
    lending = build()
    gateway.in_flight["a"] = 25  # 2.5 replicas' worth: hold = ceil(2.75) = 3
    record = lending.tick(0)
    assert (record["demand_gpus"], record["hold"]) == (2.5, 3)
    cycles = records(out, "cycles.jsonl")
    assert len(cycles) == 1 and cycles[0]["cycle"]["outcome"] == s.OK  # one of four slots was lent
    gateway.in_flight["a"] = 0
    for second in range(1, 6):
        lending.tick(second)  # the 3 s window forgets the peak; hold falls to the floor of 1
    assert records(out, "control.jsonl")[-1]["hold"] == 1
    assert len(records(out, "cycles.jsonl")) > 1


def test_lending_off_records_the_controller_but_never_lends(loop):
    build, gateway, slots, out = loop
    off = build(lending=False)
    for second in range(5):
        off.tick(second)
    assert [r["hold"] for r in records(out, "control.jsonl")] == [1] * 5
    assert not (out / "cycles.jsonl").exists() and all(item.state == windows.SERVING for item in slots)


def test_recall_event_ends_the_lease_and_finish_calls_everything_back(loop, monkeypatch):
    build, gateway, slots, out = loop
    lending = build()
    slots[0].state = windows.LENT  # as if lent earlier and still out
    gateway.in_flight["a"] = 40  # needs all four
    lending.tick(0)
    assert slots[0].recall.is_set()
    for item in slots:
        item.recall.clear()
    lending.finish()
    assert all(item.recall.is_set() for item in slots)
    waited = []
    clock = windows.LeaseClock(types.SimpleNamespace(wait=waited.append))
    clock.sleep(120)
    assert waited == [120]


def test_a_failed_cycle_stops_further_lending_and_is_raised(loop):
    build, gateway, slots, out = loop
    lending = build()

    def broken(*args, **kwargs):
        raise RuntimeError("recovery failed")

    windows.recover, original = broken, windows.recover
    try:
        lending.tick(0)
        assert isinstance(lending.failure, RuntimeError)
        assert len(records(out, "cycles.jsonl")) == 1  # the attempt was written before recovery failed
        before = lending.count
        lending.tick(1)
        assert lending.count == before  # no new lease after a failure
        with pytest.raises(RuntimeError, match="recovery failed"):
            lending.finish()
    finally:
        windows.recover = original
