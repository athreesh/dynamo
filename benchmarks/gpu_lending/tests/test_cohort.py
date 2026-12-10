# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import types

import pytest

from benchmarks.gpu_lending.cycle import schema as s
from benchmarks.gpu_lending.k8s.backend import SNAPSHOT_RESTORE
from benchmarks.gpu_lending.runner import cohort
from benchmarks.gpu_lending.tests.test_backend import Clock, FakeGateway, FakeKube, FakeRollouts


class SlotKube(FakeKube):
    """One fake cluster per slot: each slot has its own GPU."""

    def kubectl(self, *args, **kwargs):
        return json.dumps({"items": [{"metadata": {"name": n}} for n in self.pods]})

    def is_ready(self, name):  # like the real wrapper: a pod that no longer exists is not ready
        return self.pod(name) is not None and super().is_ready(name)

    def delete_pod(self, name, uid):
        super().delete_pod(name, uid)
        self.pods[name]["gone_at"] = self.clock.now_ns  # gone at once, to keep the fault test simple
        self.deleted_at[uid] = self.clock.now_ns - int(1e12)
        return True


def slot(clock, load, number):
    kube = SlotKube(clock, ready_s=20.0, gone_s=0.0)
    gateway = FakeGateway(clock)
    gateway.replicas = gateway.routed
    name = f"slot{number}-serve-0"
    gateway.routed.clear()
    gateway.routed.add(name)
    kube.create({"metadata": {"name": name, "labels": {"role": "serving"}}})
    backend = cohort.CohortBackend(
        kube, gateway, FakeRollouts(kube), kube, slot=f"slot{number}", mechanism=SNAPSHOT_RESTORE,
        serving={"restore_from": "snap"}, borrower={"model_path": "/b"}, run_id="t", clock=clock,
        load=load, low_rps=10.0, high_rps=20.0,
    )  # fmt: skip
    backend.adopt(name)
    return backend


def run(tmp_path, cycles, **kwargs):
    clock, load = Clock(), types.SimpleNamespace(rate_rps=0.0)
    backends = [slot(clock, load, 0)]
    out = tmp_path / "cycles.jsonl"
    cohort.run_cohort(backends, backends[0].kube, out, cycles=cycles, lease_s=60, clock=clock, cycle_clock=clock, **kwargs)
    return backends[0], load, [json.loads(line) for line in out.read_text().splitlines()]


def test_cohort_steps_the_load_and_writes_one_record_per_cycle(tmp_path):
    backend, load, records = run(tmp_path, 3)
    assert [r["cycle"]["cycle_id"] for r in records] == ["c0000", "c0001", "c0002"]
    assert all(r["cycle"]["outcome"] == s.OK and not r["recovered"] and r["injected"] is None for r in records)
    assert load.rate_rps == 20.0  # left at the full-pool rate between cycles
    rates = []
    backend.gateway.remove = lambda name: rates.append(load.rate_rps)
    cohort.run_cohort([backend], backend.kube, tmp_path / "more.jsonl", cycles=1, lease_s=60, clock=backend.clock, cycle_clock=backend.clock)
    assert rates == [10.0]  # lowered before the replica leaves the pool


def test_cohort_resumes_without_repeating_finished_cycles(tmp_path):
    backend, load, records = run(tmp_path, 2)
    cohort.run_cohort([backend], backend.kube, tmp_path / "cycles.jsonl", cycles=3, lease_s=60, clock=backend.clock, cycle_clock=backend.clock)
    ids = [json.loads(line)["cycle"]["cycle_id"] for line in (tmp_path / "cycles.jsonl").read_text().splitlines()]
    assert ids == ["c0000", "c0001", "c0002"]


def test_injected_restore_failure_is_recorded_and_the_slot_recovers(tmp_path):
    backend, load, records = run(tmp_path, 2, inject={0: cohort.KILL_RESTORE}, recall_timeout_s=60)
    first, second = records
    assert first["injected"] == cohort.KILL_RESTORE and first["cycle"]["outcome"] != s.OK
    assert first["cycle"]["outcome"] == s.TIMEOUT and first["cycle"]["failed_phase"] == s.ENGINE_READY
    assert first["recovered"] is True
    assert second["cycle"]["outcome"] == s.OK and second["injected"] is None
    assert backend.serving_name in backend.gateway.replicas


def test_audit_stops_on_an_untracked_pod(tmp_path):
    clock, load = Clock(), types.SimpleNamespace(rate_rps=0.0)
    backend = slot(clock, load, 0)
    backend.kube.pods["orphan-borrow-9"] = {"uid": "x", "at": 0, "gone_at": None, "m": {}}
    with pytest.raises(RuntimeError, match="untracked pods .'orphan-borrow-9'."):
        cohort.run_cohort([backend], backend.kube, tmp_path / "c.jsonl", cycles=1, lease_s=60, clock=clock, cycle_clock=clock)
    assert not (tmp_path / "c.jsonl").exists()
