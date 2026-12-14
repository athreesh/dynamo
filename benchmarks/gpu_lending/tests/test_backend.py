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

    def __init__(self, clock, ready_s=20.0, gone_s=2.0, stuck=(), fail_create=(), host_lag_s=0.0, nvml_lag_s=0.0,
                 bind_s=0.0, exec_s=0.0):  # fmt: skip
        self.bind_s, self.exec_s = bind_s, exec_s  # a pod has a node after bind_s and answers exec after exec_s
        self.host_lag_s, self.nvml_lag_s, self.deleted_at = host_lag_s, nvml_lag_s, {}
        self.clock, self.ready_s, self.gone_s, self.stuck = clock, ready_s, gone_s, set(stuck)
        self.fail_create = set(fail_create)
        self.pods, self.log, self.count = {}, [], 0

    def create(self, manifest):
        name = manifest["metadata"]["name"]
        if manifest["metadata"]["labels"]["role"] in self.fail_create:
            raise RuntimeError("create failed")
        assert not self.pods, f"{name} created while another pod object exists"
        held = [u for u in self.deleted_at if not (self.host_pod_gone(u) and self.gpu_idle("GPU-0"))]
        assert not held, f"{name} created while the node still holds the GPU for {held}"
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
        self.deleted_at[uid] = self.clock.now_ns
        self.log.append(("delete", name))
        return True

    def gpu_uuid(self, name):
        if "borrow" in name and self.clock.now_ns - self.pods[name]["at"] < self.exec_s * 1e9:
            raise RuntimeError("container not found")
        return "GPU-b" if "borrow" in name else "GPU-0"

    # Host view: the node lets go later than the virtual pod object disappears.
    def host_pod_gone(self, uid):
        return self.clock.now_ns >= self.deleted_at[uid] + (self.gone_s + self.host_lag_s) * 1e9

    def host_pod_bound(self, uid):
        return any(p["uid"] == uid and self.clock.now_ns - p["at"] >= self.bind_s * 1e9 for p in self.pods.values())

    def gpu_idle(self, gpu_uuid):
        assert gpu_uuid is not None
        last = max(self.deleted_at.values(), default=None)
        return last is None or self.clock.now_ns >= last + (self.gone_s + self.nvml_lag_s) * 1e9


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
    """The borrower finishes one more trajectory while it terminates."""

    def __init__(self, kube):
        self.kube = kube

    def first_token(self, lease, deadline, stop):
        self.stop = stop

    def work(self, lease):
        if self.kube.pod(lease) is not None:
            return s.BorrowerWork(3, 3000, 1250)
        return s.BorrowerWork(4, 4000, 250)


def make(clock, mechanism=SNAPSHOT_RESTORE, run_id="t", **kube_args):
    kube = FakeKube(clock, **kube_args)
    kube.create({"metadata": {"name": "slot0-serve-0", "labels": {"role": "serving"}}})
    serving = {"restore_from": "snap"} if mechanism == SNAPSHOT_RESTORE else {"model_path": "/m"}
    backend = KubeBackend(
        kube, FakeGateway(clock), FakeRollouts(kube), kube, slot="slot0", mechanism=mechanism,
        serving=serving, borrower={"model_path": "/b"}, run_id=run_id, clock=clock,
    )  # fmt: skip
    backend.adopt("slot0-serve-0")
    return backend, kube


@pytest.mark.parametrize("mechanism", [SNAPSHOT_RESTORE, COLD_START])
def test_clean_cycle_sequences_the_handoff(mechanism):
    clock = Clock()
    backend, kube = make(clock, mechanism)
    result = run_cycle(backend, "c1", lease_s=120, clock=clock)
    assert result.outcome == s.OK and result.mechanism == mechanism
    assert backend.rollouts.stop() is False  # the borrower wait gets the hook; by default nothing interrupts it
    assert kube.log == [
        ("apply", "slot0-serve-0"), ("delete", "slot0-serve-0"), ("apply", "slot0-t-borrow-1"),
        ("delete", "slot0-t-borrow-1"), ("apply", "slot0-t-serve-1"),
    ]  # fmt: skip
    assert result.work.tokens_completed == 4000 and backend.gateway.routed == {"slot0-t-serve-1"}
    assert result.recall_seconds == pytest.approx(2.0 + 20.0 + 0.5, abs=0.5)
    assert {"slot0-t-borrow-1", "slot0-t-serve-1", "borrower_kubelet_released_ns"} <= set(result.identity)
    gpus = {k: result.identity[k] for k in ("serving_gpu_before", "borrower_gpu", "serving_gpu_after")}
    assert gpus == {"serving_gpu_before": "GPU-0", "borrower_gpu": "GPU-b", "serving_gpu_after": "GPU-0"}
    assert result.work.trajectories_completed == 4  # read after the borrower exited, not at the delete
    restored = kube.pods["slot0-t-serve-1"]["m"]["metadata"].get("annotations")
    assert (restored is not None) == (mechanism == SNAPSHOT_RESTORE)
    kube.stuck, backend.interrupted = {"borrower"}, lambda: True  # recalled while the borrower never gets ready
    again = run_cycle(backend, "c2", lease_s=120, clock=clock)
    assert again.outcome == s.OK and kube.log[-2:] == [("delete", "slot0-t-borrow-2"), ("apply", "slot0-t-serve-2")]
    assert again.identity["borrower_gpu"] == "GPU-b"  # unready, but on the node: its GPU is still learned and checked


def interrupted_cycle(**kube_args):
    clock = Clock()
    backend, kube = make(clock, stuck={"borrower"}, **kube_args)
    backend.interrupted = lambda: True  # the recall arrives while the borrower is still starting
    return backend, kube, run_cycle(backend, "c1", lease_s=120, recall_timeout_s=60, clock=clock)


def test_recalled_borrower_that_never_reached_the_node_needs_no_device_check():
    backend, kube, result = interrupted_cycle(bind_s=1e6)
    assert result.outcome == s.OK and "borrower_gpu" not in result.identity
    assert result.identity["borrower_never_bound"] == result.identity["borrower_nvml_unobserved"] == "slot0-t-borrow-1"
    assert "borrower_kubelet_released_ns" in result.identity and "borrower_nvml_released_ns" not in result.identity


def test_recalled_unready_borrower_on_the_node_waits_for_its_gpu_to_be_idle():
    # exec answers after 5 s; the GPU stays busy 8 s after the pod objects are gone. FakeKube.create refuses a
    # serving pod while the node still holds the GPU, so an OK cycle shows the device check ran.
    backend, kube, result = interrupted_cycle(exec_s=5.0, nvml_lag_s=8.0)
    assert result.outcome == s.OK and result.identity["borrower_gpu"] == "GPU-b"
    assert "borrower_nvml_released_ns" in result.identity and "borrower_never_bound" not in result.identity


def test_borrower_on_the_node_with_no_known_gpu_is_refused_and_nothing_is_created():
    backend, kube, result = interrupted_cycle(exec_s=1e6, nvml_lag_s=8.0)
    assert result.outcome != s.OK and result.failed_phase == s.DEVICE_RELEASED and "GPU unknown" in result.error
    with pytest.raises(RuntimeError, match="GPU unknown"):
        backend.confirm_released(backend.clock.monotonic() + 60)
    assert kube.log[-1] == ("delete", "slot0-t-borrow-1")  # no serving pod was created after it


def test_slow_serving_start_is_a_timeout_and_slot_can_cycle_again():
    clock = Clock()
    backend, kube = make(clock, ready_s=100.0)
    result = run_cycle(backend, "c1", lease_s=60, lend_timeout_s=900, recall_timeout_s=60, clock=clock)
    assert result.outcome == s.TIMEOUT and result.failed_phase == s.ENGINE_READY
    assert backend.serving_name == "slot0-t-serve-1" and backend.borrower_name is None


def test_borrower_that_never_starts_is_cleaned_up():
    clock = Clock()
    backend, kube = make(clock, stuck={"borrower"})
    result = run_cycle(backend, "c1", lease_s=60, lend_timeout_s=30, clock=clock)
    assert result.outcome == s.TIMEOUT and result.failed_phase == s.BORROWER_STARTED
    assert kube.log[-1] == ("delete", "slot0-t-borrow-1") and result.cleanup_error is None


def test_failed_borrower_create_leaves_nothing_to_delete():
    clock = Clock()
    backend, kube = make(clock, fail_create={"borrower"})
    result = run_cycle(backend, "c1", lease_s=60, clock=clock)
    assert result.outcome == s.FAILED and result.failed_phase == s.BORROWER_STARTED
    assert backend.borrower_name is None and result.cleanup_error is None
    assert [entry for entry in kube.log if entry[0] == "delete"] == [("delete", "slot0-serve-0")]


def test_serving_waits_for_the_node_not_for_the_virtual_pod():
    clock = Clock()
    backend, kube = make(clock, host_lag_s=5.0, nvml_lag_s=8.0)
    result = run_cycle(backend, "c1", lease_s=60, clock=clock)
    assert result.outcome == s.OK  # the fake asserts no pod is created while the node holds the GPU
    seen = {k: int(v) / 1e9 for k, v in result.identity.items() if k.startswith("borrower_") and k.endswith("_ns")}
    stopped = result.at(s.BORROWER_STOPPED) / 1e9
    assert seen["borrower_virtual_pod_gone_ns"] - stopped == pytest.approx(2.0, abs=0.3)
    assert seen["borrower_kubelet_released_ns"] - stopped == pytest.approx(7.0, abs=0.3)
    assert seen["borrower_nvml_released_ns"] - stopped == pytest.approx(10.0, abs=0.3)
    assert result.seconds(s.BORROWER_STOPPED, s.DEVICE_RELEASED) == pytest.approx(10.0, abs=0.3)


def test_node_that_never_releases_blocks_serving_and_times_out():
    clock = Clock()
    backend, kube = make(clock, nvml_lag_s=1e6)
    result = run_cycle(backend, "c1", lease_s=60, lend_timeout_s=30, clock=clock)
    assert result.outcome == s.TIMEOUT and result.failed_phase == s.SERVING_RELEASED
    assert [e for e in kube.log if e[0] == "apply"] == [("apply", "slot0-serve-0")]


def test_second_cycle_on_a_slot_records_only_its_own_pods():
    clock = Clock()
    backend, _ = make(clock)
    run_cycle(backend, "c1", lease_s=60, clock=clock)
    second = run_cycle(backend, "c2", lease_s=60, clock=clock)
    assert second.outcome == s.OK
    pods_seen = {k for k in second.identity if k.startswith("slot0-")}
    assert pods_seen == {"slot0-t-serve-1", "slot0-t-borrow-2", "slot0-t-serve-2"}


def test_ledger_trouble_never_touches_the_recall():
    clock = Clock()
    backend, kube = make(clock)

    def slow_then_broken(lease):
        clock.sleep(500)  # far beyond the recall deadline
        raise OSError("stale file handle")

    backend.rollouts.work = slow_then_broken
    result = run_cycle(backend, "c1", lease_s=60, recall_timeout_s=60, clock=clock)
    assert result.outcome == s.OK and backend.gateway.routed == {"slot0-t-serve-1"}
    assert result.recall_seconds < 60 and result.work_error == "OSError: stale file handle"
    assert result.work == s.BorrowerWork()


def test_a_later_back_end_on_the_same_slot_never_reuses_a_pod_name():
    first, _ = make(Clock(), run_id=None)
    second, _ = make(Clock(), run_id=None)
    for backend in (first, second):
        run_cycle(backend, "c1", lease_s=60, clock=backend.clock)
    names = [{k for k in b.identity() if "borrow" in k and not k.startswith("borrower_")} for b in (first, second)]
    assert len(names[0]) == len(names[1]) == 1 and names[0].isdisjoint(names[1])


def test_mechanism_must_match_the_serving_spec():
    with pytest.raises(ValueError):
        KubeBackend(None, None, None, None, slot="s", mechanism=COLD_START, serving={"restore_from": "x"}, borrower={})
    with pytest.raises(ValueError):
        KubeBackend(None, None, None, None, slot="s", mechanism="sleep", serving={}, borrower={})
