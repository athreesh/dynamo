# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from benchmarks.gpu_lending.cycle import schema as s
from benchmarks.gpu_lending.cycle.fake import FakeClock
from benchmarks.gpu_lending.cycle.machine import run_cycle
from benchmarks.gpu_lending.k8s.backend import COLD_START, SNAPSHOT_RESTORE, KubeBackend


class Clock(FakeClock):
    def monotonic(self):
        return self.now_ns / 1e9


class FakeKube:
    """Pods become ready ready_s after apply and vanish gone_s after delete."""

    namespace = "ns"

    def __init__(self, clock, ready_s=20.0, gone_s=2.0, stuck=(), fail_create=()):
        self.clock, self.ready_s, self.gone_s, self.stuck = clock, ready_s, gone_s, set(stuck)
        self.fail_create = set(fail_create)
        self.pods, self.log, self.count = {}, [], 0

    def create(self, manifest):
        name = manifest["metadata"]["name"]
        if manifest["metadata"]["labels"]["role"] in self.fail_create:
            raise RuntimeError("create failed")
        gpus = sum(1 for p in self.pods.values() if p["gone_at"] is None)
        assert gpus == 0, f"{name} created while another pod still holds the GPU"
        self.count += 1
        self.pods[name] = {"uid": f"uid-{self.count}", "at": self.clock.now_ns, "gone_at": None, "m": manifest}
        self.log.append(("apply", name))
        return self.pods[name]["uid"]

    def pod(self, name):
        pod = self.pods.get(name)
        if pod is None or (pod["gone_at"] is not None and self.clock.now_ns >= pod["gone_at"]):
            self.pods.pop(name, None)
            return None
        return {"metadata": {"uid": pod["uid"]}, "status": {"podIP": "10.0.0.9"}}

    def is_ready(self, name):
        role = self.pods[name]["m"]["metadata"]["labels"]["role"]
        return role not in self.stuck and self.clock.now_ns - self.pods[name]["at"] >= self.ready_s * 1e9

    def delete_pod(self, name, uid):
        assert uid and self.pods[name]["uid"] == uid
        self.pods[name]["gone_at"] = self.clock.now_ns + int(self.gone_s * 1e9)
        self.log.append(("delete", name))
        return True


class FakeGateway:
    def __init__(self, clock):
        self.clock, self.routed = clock, {"slot0-serve-0"}

    def remove(self, name):
        self.routed.discard(name)

    def wait_drained(self, name, deadline):
        self.clock.sleep(3)

    def add(self, name, ip):
        self.routed.add(name)

    def first_token(self, ip, deadline):
        self.clock.sleep(0.5)

    def recall_endpoint(self, name, deadline):
        start = self.clock.now_ns
        self.clock.sleep(30)
        return start


class FakeRollouts:
    def first_token(self, lease, deadline):
        pass

    def work(self, lease):
        return s.BorrowerWork(4, 4000, 250)


def make(clock, mechanism=SNAPSHOT_RESTORE, **kube_args):
    kube = FakeKube(clock, **kube_args)
    kube.create({"metadata": {"name": "slot0-serve-0", "labels": {"role": "serving"}}})
    serving = {"restore_from": "snap"} if mechanism == SNAPSHOT_RESTORE else {"model_path": "/m"}
    backend = KubeBackend(
        kube, FakeGateway(clock), FakeRollouts(), slot="slot0", mechanism=mechanism,
        serving=serving, borrower={"model_path": "/b"}, clock=clock,
    )  # fmt: skip
    backend.adopt("slot0-serve-0")
    return backend, kube


@pytest.mark.parametrize("mechanism", [SNAPSHOT_RESTORE, COLD_START])
def test_clean_cycle_sequences_the_handoff(mechanism):
    clock = Clock()
    backend, kube = make(clock, mechanism)
    result = run_cycle(backend, "c1", lease_s=120, clock=clock)
    assert result.outcome == s.OK and result.mechanism == mechanism
    assert kube.log == [
        ("apply", "slot0-serve-0"), ("delete", "slot0-serve-0"), ("apply", "slot0-borrow-1"),
        ("delete", "slot0-borrow-1"), ("apply", "slot0-serve-1"),
    ]  # fmt: skip
    assert result.work.tokens_completed == 4000 and backend.gateway.routed == {"slot0-serve-1"}
    assert result.recall_seconds == pytest.approx(2.0 + 20.0 + 0.5, abs=0.5)
    assert set(result.identity) == {"slot0-borrow-1", "slot0-serve-1"}
    restored = kube.pods["slot0-serve-1"]["m"]["metadata"].get("annotations")
    assert (restored is not None) == (mechanism == SNAPSHOT_RESTORE)


def test_slow_serving_start_is_a_timeout_and_slot_can_cycle_again():
    clock = Clock()
    backend, kube = make(clock, ready_s=100.0)
    result = run_cycle(backend, "c1", lease_s=60, lend_timeout_s=900, recall_timeout_s=60, clock=clock)
    assert result.outcome == s.TIMEOUT and result.failed_phase == s.ENGINE_READY
    assert backend.serving_name == "slot0-serve-1" and backend.borrower_name is None


def test_borrower_that_never_starts_is_cleaned_up():
    clock = Clock()
    backend, kube = make(clock, stuck={"borrower"})
    result = run_cycle(backend, "c1", lease_s=60, lend_timeout_s=30, clock=clock)
    assert result.outcome == s.TIMEOUT and result.failed_phase == s.BORROWER_STARTED
    assert kube.log[-1] == ("delete", "slot0-borrow-1") and result.cleanup_error is None


def test_failed_borrower_create_leaves_nothing_to_delete():
    clock = Clock()
    backend, kube = make(clock, fail_create={"borrower"})
    result = run_cycle(backend, "c1", lease_s=60, clock=clock)
    assert result.outcome == s.FAILED and result.failed_phase == s.BORROWER_STARTED
    assert backend.borrower_name is None and result.cleanup_error is None
    assert [entry for entry in kube.log if entry[0] == "delete"] == [("delete", "slot0-serve-0")]


def test_mechanism_must_match_the_serving_spec():
    with pytest.raises(ValueError):
        KubeBackend(None, None, None, slot="s", mechanism=COLD_START, serving={"restore_from": "x"}, borrower={})
    with pytest.raises(ValueError):
        KubeBackend(None, None, None, slot="s", mechanism="sleep", serving={}, borrower={})
