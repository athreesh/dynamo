# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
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


def control_backend(clock, number):
    """A lending-off slot: the same fakes as the lending arm, with the scale-only back end."""
    lending = make_backend(clock, types.SimpleNamespace(rate_rps=0.0), number)
    backend = windows.ScaleOnlyBackend(
        lending.kube, lending.gateway, lending.rollouts, lending.host, slot=f"slot{number}",
        mechanism=lending.mechanism, serving=lending.serving, borrower=None, run_id="t", clock=clock,
    )  # fmt: skip
    backend.adopt(lending.serving_name)
    return backend


@pytest.fixture
def loop(tmp_path, monkeypatch):
    monkeypatch.setattr(windows.threading, "Thread", InstantThread)
    gateway = types.SimpleNamespace(in_flight={"a": 0})

    def build(lending=True):
        clock = Clock()
        load = types.SimpleNamespace(rate_rps=0.0)
        backends = [make_backend(clock, load, n) if lending else control_backend(clock, n) for n in range(4)]
        slots = [windows.Slot(b) for b in backends]
        for item in slots:
            item.backend.gateway.in_flight = gateway.in_flight
        out = tmp_path / ("on" if lending else "off")
        out.mkdir(exist_ok=True)
        made = windows.LendingLoop(
            slots, gateway, HoldController(capacity=4, margin=0.1, window_s=3), slots_per_replica=10,
            out_dir=str(out), max_lease_s=120, cycle_clock=clock,
        )  # fmt: skip
        made.tick = lambda t_s, tick=made.tick: tick(t_s + 3)  # tests start after the 3 s look-back
        return made, slots, out

    return build, gateway


def records(path, name):
    return [r for r in map(json.loads, (path / name).read_text().splitlines()) if "recovery" not in r]


def test_controller_lends_idle_slots_and_keeps_what_demand_needs(loop):
    build, gateway = loop
    lending, slots, out = build()
    gateway.in_flight["a"] = 25  # 2.5 replicas' worth: hold = ceil(2.75) = 3
    assert lending.tick(-3)["hold"] == 4 and lending.count == 0  # the run's first second: nothing is lent yet
    assert slots[0].backend.interrupted == slots[0].recall.is_set  # a recall can cut a borrower's start short
    record = lending.tick(0)
    assert (record["demand_gpus"], record["hold"]) == (2.5, 3)
    cycles = records(out, "cycles.jsonl")
    assert len(cycles) == 1 and cycles[0]["cycle"]["outcome"] == s.OK  # one of four slots was lent
    gateway.in_flight["a"] = 0
    for second in range(1, 6):
        lending.tick(second)  # the 3 s window forgets the peak; hold falls to the floor of 1
    assert records(out, "control.jsonl")[-1]["hold"] == 1
    assert len(records(out, "cycles.jsonl")) > 1


def test_both_arms_scale_the_same_and_only_the_lending_arm_starts_a_borrower(loop):
    build, gateway = loop
    seen = {}
    for arm in (True, False):
        made, slots, out = build(lending=arm)
        for second, in_flight in enumerate([25, 25, 0, 0, 0, 0, 0, 35]):
            gateway.in_flight["a"] = in_flight
            made.tick(second)
        cycles = records(out, "cycles.jsonl")
        created = [name for item in slots for kind, name in item.backend.kube.log if kind == "apply"]
        seen[arm] = {
            "holds": [r["hold"] for r in records(out, "control.jsonl")],
            "scale_downs": len(cycles),
            "ok": all(c["cycle"]["outcome"] == s.OK for c in cycles),
            "borrowers": sum("borrow" in name for name in created),
            "work": sum(c["cycle"]["work"]["tokens_completed"] for c in cycles),
        }
    on, off = seen[True], seen[False]
    assert on["holds"] == off["holds"] and on["scale_downs"] == off["scale_downs"] > 0 and on["ok"] and off["ok"]
    assert on["borrowers"] == on["scale_downs"] and on["work"] > 0
    assert off["borrowers"] == 0 and off["work"] == 0  # the control releases the GPU and leaves it idle


def test_recall_event_ends_the_lease_and_finish_calls_everything_back(loop):
    build, gateway = loop
    lending, slots, out = build()
    slots[0].state = windows.LENT  # as if lent earlier and still out
    slots[0].backend.gateway.replicas.clear()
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


def test_recalls_still_in_progress_count_toward_the_target(loop):
    build, gateway = loop
    lending, slots, out = build()
    for item in slots[1:]:
        item.state = windows.LENT  # three lent, one serving; none of the recalls below will finish
        item.backend.gateway.replicas.clear()
    gateway.in_flight["a"] = 25  # hold 3: two more replicas are needed
    for second in range(4):
        lending.tick(second)
    assert [item.recall.is_set() for item in slots[1:]] == [True, True, False]  # not a third on later ticks
    gateway.in_flight["a"] = 40  # hold 4: now the last one is needed too
    lending.tick(4)
    assert slots[3].recall.is_set()


def test_a_routable_replica_counts_as_serving_while_its_cycle_is_still_finishing(loop):
    build, gateway = loop
    lending, slots, out = build()
    slots[0].state, slots[0].thread = windows.LENT, object()  # recalled and routable; its cycle has not returned
    slots[0].recall.set()
    record = lending.tick(0)  # no demand: hold 1
    # Counted as serving, it lets all three idle slots go (their cycles run inline here and return).
    # Had it been counted as lent, only two could have gone.
    assert len(records(out, "cycles.jsonl")) == 3 and record["serving"] == 4
    backend = windows.WindowBackend.__new__(windows.WindowBackend)
    backend.clock = types.SimpleNamespace(monotonic_ns=lambda: 42)
    assert backend.wait_recall_endpoint(deadline=0.0) == 42  # no wait for per-recall evidence


def test_a_failed_cycle_stops_further_lending_and_is_raised(loop, monkeypatch):
    build, gateway = loop
    lending, slots, out = build()

    def broken(*args, **kwargs):
        raise RuntimeError("recovery failed")

    monkeypatch.setattr(windows, "recover", broken)
    lending.tick(0)
    assert isinstance(lending.failure, RuntimeError)
    assert len(records(out, "cycles.jsonl")) == 1  # the attempt was written before recovery failed
    before = lending.count
    lending.tick(1)
    assert lending.count == before  # no new lease after a failure
    with pytest.raises(RuntimeError, match="recovery failed"):
        lending.finish()


def test_a_repeated_launch_cannot_reuse_an_output_directory(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "aiohttp", types.SimpleNamespace())
    with pytest.raises(FileExistsError):
        windows.main(["--config", "c", "--schedule", "s", "--arm", "control", "--out", str(tmp_path)])
