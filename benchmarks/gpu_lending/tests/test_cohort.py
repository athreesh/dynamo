# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import fcntl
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
        if self.pod(name) is None:
            return False  # like the real wrapper: deleting an absent pod is not an error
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
    return backends[0], load, read(out)


def read(path, kind="cycle"):
    return [r for r in map(json.loads, path.read_text().splitlines()) if kind in r]


def test_cohort_steps_the_load_and_writes_one_record_per_cycle(tmp_path):
    backend, load, records = run(tmp_path, 3)
    assert [r["cycle"]["cycle_id"] for r in records] == ["c0000", "c0001", "c0002"]
    assert all(r["cycle"]["outcome"] == s.OK and r["injected"] is None for r in records)
    assert [r["recovery"]["acted"] for r in read(tmp_path / "cycles.jsonl", "recovery")] == [False] * 3
    assert load.rate_rps == 20.0  # left at the full-pool rate between cycles
    rates = []
    backend.gateway.remove = lambda name: rates.append(load.rate_rps)
    cohort.run_cohort([backend], backend.kube, tmp_path / "more.jsonl", cycles=1, lease_s=60, clock=backend.clock, cycle_clock=backend.clock)
    assert rates == [10.0]  # lowered before the replica leaves the pool


def test_cohort_resumes_without_repeating_finished_cycles(tmp_path):
    backend, load, records = run(tmp_path, 2)
    cohort.run_cohort([backend], backend.kube, tmp_path / "cycles.jsonl", cycles=3, lease_s=60, clock=backend.clock, cycle_clock=backend.clock)
    ids = [r["cycle"]["cycle_id"] for r in read(tmp_path / "cycles.jsonl")]
    assert ids == ["c0000", "c0001", "c0002"]


def test_injected_restore_failure_is_recorded_and_the_slot_recovers(tmp_path):
    backend, load, records = run(tmp_path, 2, inject={0: cohort.KILL_RESTORE}, recall_timeout_s=60)
    first, second = records
    assert first["injected"] == cohort.KILL_RESTORE and first["cycle"]["outcome"] != s.OK
    assert first["cycle"]["outcome"] == s.TIMEOUT and first["cycle"]["failed_phase"] == s.ENGINE_READY
    assert [r["recovery"]["acted"] for r in read(tmp_path / "cycles.jsonl", "recovery")] == [True, False]
    assert second["cycle"]["outcome"] == s.OK and second["injected"] is None
    assert backend.serving_name in backend.gateway.replicas


def test_a_failed_recovery_keeps_the_attempt_on_record_and_resume_does_not_repeat_it(tmp_path, monkeypatch):
    clock, load = Clock(), types.SimpleNamespace(rate_rps=0.0)
    backend, out = slot(clock, load, 0), tmp_path / "cycles.jsonl"

    def broken(*args):
        raise OSError("node gone")

    monkeypatch.setattr(cohort, "recover", broken)
    args = dict(cycles=3, lease_s=60, clock=clock, cycle_clock=clock, recall_timeout_s=60)
    with pytest.raises(RuntimeError, match="could not be recovered: OSError: node gone"):
        cohort.run_cohort([backend], backend.kube, out, inject={0: cohort.KILL_RESTORE}, **args)
    assert [r["cycle"]["outcome"] for r in read(out)] == [s.TIMEOUT]  # the failed recall is on disk
    assert read(out, "recovery")[0]["recovery"]["error"] == "OSError: node gone"
    assert cohort.completed(out) == {"c0000"}  # a resume starts at c0001 and cannot replace it


def test_recovery_creates_nothing_while_a_timed_out_borrower_still_holds_the_gpu(tmp_path):
    clock, load = Clock(), types.SimpleNamespace(rate_rps=0.0)
    backend, out = slot(clock, load, 0), tmp_path / "cycles.jsonl"
    backend.host = types.SimpleNamespace(host_pod_gone=lambda uid: True, gpu_idle=lambda gpu: gpu != "GPU-b")
    args = dict(cycles=2, lease_s=60, clock=clock, cycle_clock=clock, recall_timeout_s=60, recover_timeout_s=120)
    with pytest.raises(RuntimeError, match="could not be recovered: StepTimeout"):
        cohort.run_cohort([backend], backend.kube, out, **args)
    cycle = read(out)[0]["cycle"]
    assert (cycle["outcome"], cycle["failed_phase"]) == (s.TIMEOUT, s.DEVICE_RELEASED)
    assert not any("serve-1" in name for _, name in backend.kube.log)  # no serving pod was created
    assert backend.unreleased is not None and backend.unreleased[2] == "GPU-b"


def test_audit_stops_on_an_untracked_pod(tmp_path):
    clock, load = Clock(), types.SimpleNamespace(rate_rps=0.0)
    backend = slot(clock, load, 0)
    backend.kube.pods["orphan-borrow-9"] = {"uid": "x", "at": 0, "gone_at": None, "m": {}}
    with pytest.raises(RuntimeError, match="untracked pods .'orphan-borrow-9'."):
        cohort.run_cohort([backend], backend.kube, tmp_path / "c.jsonl", cycles=1, lease_s=60, clock=clock, cycle_clock=clock)
    assert not (tmp_path / "c.jsonl").exists()


def test_start_and_resume_need_the_full_pool_and_the_recorded_settings(tmp_path):
    settings = {"pool_size": 8, "capacity_rps": 4.0, "high": 7.5, "concurrent": 1, "ledger_dir": str(tmp_path)}
    with open(tmp_path / "pool.lock", "w") as other:  # another runner on this pool, writing elsewhere
        fcntl.flock(other, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            cohort.check_start(tmp_path / "elsewhere", settings, ready_pods=8)
    with pytest.raises(RuntimeError, match="7 serving replicas are ready; the cohort needs 8"):
        cohort.check_start(tmp_path, settings, ready_pods=7)
    assert not (tmp_path / "settings.json").exists()
    cohort.check_start(tmp_path, settings, ready_pods=8)  # first start records the settings
    cohort.check_start(tmp_path, dict(settings), ready_pods=8)  # an identical resume is fine
    with pytest.raises(RuntimeError, match="needs 8"):  # resume after a failed recovery left one slot empty
        cohort.check_start(tmp_path, settings, ready_pods=7)
    with pytest.raises(RuntimeError, match="settings differ from the recorded cohort in .'high'."):
        cohort.check_start(tmp_path, {**settings, "high": 7.25}, ready_pods=8)
    with pytest.raises(RuntimeError, match="settings differ from the recorded cohort in .'concurrent'."):
        cohort.check_start(tmp_path, {**settings, "concurrent": 2}, ready_pods=8)
