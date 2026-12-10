# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import types

import pytest

from benchmarks.gpu_lending.k8s.host import HostObserver
from benchmarks.gpu_lending.k8s.kube import Kube, phase_events, pod_timeline, restore_summary


def test_pod_timeline_and_phase_events():
    pod = {
        "metadata": {"creationTimestamp": "2026-12-10T01:22:26Z"},
        "status": {
            "conditions": [
                {"type": "Ready", "status": "True", "lastTransitionTime": "2026-12-10T01:22:50Z"},
                {"type": "nvidia.com/Restored", "status": "True", "lastTransitionTime": "2026-12-10T01:22:49Z"},
                {"type": "Other", "status": "False", "lastTransitionTime": "2026-12-10T01:22:27Z"},
            ],
            "containerStatuses": [{"state": {"running": {"startedAt": "2026-12-10T01:22:29Z"}}}],
        },
    }
    assert pod_timeline(pod) == {"Ready": 24.0, "nvidia.com/Restored": 23.0, "ContainerStarted": 3.0}
    log = 'noise\nLEND_PHASE {"phase": "wake", "event": "end", "elapsed_ns": 151000000}\nmore'
    assert phase_events(log) == [{"phase": "wake", "event": "end", "elapsed_ns": 151000000}]


def test_restore_summary_matches_only_the_named_pod():
    line = '2026-12-10T01:22:49Z\tINFO\tRestore timing summary\t{"pod": "%s", "restore": {"duration": "%s"}}'
    log = "\n".join([line % ("ns/other", "9s"), line % ("ns/r0", "20.05s"), "unrelated {"])
    assert restore_summary(log, "ns", "r0") == {"duration": "20.05s"}
    assert restore_summary(log, "ns", "missing") is None


def fake_run(outputs, calls, stderr="boom"):
    def run(command, input=None, capture_output=True, text=True):
        calls.append((command, input))
        code, out = outputs.pop(0)
        return types.SimpleNamespace(returncode=code, stdout=out, stderr=stderr)

    return run


def test_kube_always_passes_kubeconfig_and_namespace():
    calls = []
    kube = Kube("/kc", "ns", run=fake_run([(0, "{}")], calls))
    kube.apply({"kind": "Pod"})
    assert calls[0][0][:5] == ["kubectl", "--kubeconfig", "/kc", "-n", "ns"] and json.loads(calls[0][1]) == {"kind": "Pod"}


def test_delete_sends_the_uid_as_a_server_side_precondition():
    calls = []
    kube = Kube("/kc", "ns", run=fake_run([(0, "")], calls))
    assert kube.delete_pod("b0", uid="u1") is True
    command, body = calls[0]
    assert command[-5:] == ["delete", "--raw", "/api/v1/namespaces/ns/pods/b0", "-f", "-"]
    assert json.loads(body)["preconditions"] == {"uid": "u1"}
    assert len(calls) == 1  # no read-then-delete window


def test_delete_propagates_a_refused_precondition_and_tolerates_absence():
    conflict = "Error from server (Conflict): Precondition failed: UID in precondition: old, UID in object meta: new"
    with pytest.raises(RuntimeError, match="Precondition failed"):
        Kube("/kc", "ns", run=fake_run([(1, "")], [], stderr=conflict)).delete_pod("b0", uid="old")
    gone = 'Error from server (NotFound): pods "b0" not found'
    assert Kube("/kc", "ns", run=fake_run([(1, "")], [], stderr=gone)).delete_pod("b0", uid="x") is False


def test_create_returns_the_uid_and_delete_refuses_a_missing_one():
    calls = []
    kube = Kube("/kc", "ns", run=fake_run([(0, '{"metadata": {"uid": "u9"}}')], calls))
    assert kube.create({"kind": "Pod"}) == "u9" and calls[0][0][5:] == ["create", "-f", "-", "-o", "json"]
    for missing in (None, "", 7):
        with pytest.raises(ValueError, match="without its UID"):
            kube.delete_pod("b0", uid=missing)
    assert len(calls) == 1  # no delete request was sent


def test_failed_kubectl_raises_and_failed_pod_is_not_ready():
    with pytest.raises(RuntimeError, match="boom"):
        Kube("/kc", "ns", run=fake_run([(1, "")], [])).kubectl("get", "pods")
    failed = json.dumps({"metadata": {"uid": "u"}, "status": {"phase": "Failed"}})
    with pytest.raises(RuntimeError, match="failed"):
        Kube("/kc", "ns", run=fake_run([(0, failed)], [])).is_ready("s0")


def test_host_observer_matches_the_virtual_uid_and_the_gpu():
    host_pods = json.dumps({"items": [{"metadata": {"annotations": {"vcluster.loft.sh/uid": "u1"}}}, {"metadata": {}}]})
    seen = "GPU-aaa\nGPU-bbb\nGPU-ccc\n---\nGPU-aaa, 100\nGPU-bbb, 200\n"
    host = Kube("/host", "hns", run=fake_run([(0, host_pods), (0, host_pods)], []))
    calls = []
    nvml = Kube("/v", "snapshot", run=fake_run([(0, seen)] * 3, calls))
    observer = HostObserver(host, nvml, "agent-x", "agent")
    assert observer.host_pod_gone("u1") is False and observer.host_pod_gone("u2") is True
    assert observer.gpu_idle("GPU-bbb") is False  # visible and busy
    assert observer.gpu_idle("GPU-ccc") is True  # visible and idle
    with pytest.raises(RuntimeError, match="cannot see GPU GPU-zzz"):
        observer.gpu_idle("GPU-zzz")  # not visible: no evidence either way
    assert calls[0][0][5:9] == ["exec", "agent-x", "-c", "agent"]
