# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import types

import pytest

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


def fake_run(outputs, calls):
    def run(command, input=None, capture_output=True, text=True):
        calls.append((command, input))
        code, out = outputs.pop(0)
        return types.SimpleNamespace(returncode=code, stdout=out, stderr="boom")

    return run


def test_kube_always_passes_kubeconfig_and_namespace():
    calls = []
    kube = Kube("/kc", "ns", run=fake_run([(0, "")], calls))
    kube.apply({"kind": "Pod"})
    assert calls[0][0][:5] == ["kubectl", "--kubeconfig", "/kc", "-n", "ns"] and json.loads(calls[0][1]) == {"kind": "Pod"}


def test_delete_refuses_a_pod_with_a_different_uid():
    pod = json.dumps({"metadata": {"uid": "new"}})
    calls = []
    kube = Kube("/kc", "ns", run=fake_run([(0, pod)], calls))
    with pytest.raises(RuntimeError, match="not deleting"):
        kube.delete_pod("b0", uid="old")
    assert len(calls) == 1
    kube = Kube("/kc", "ns", run=fake_run([(0, pod), (0, "")], calls := []))
    assert kube.delete_pod("b0", uid="new") and calls[1][0][-3:] == ["pod", "b0", "--wait=false"]
    assert Kube("/kc", "ns", run=fake_run([(0, "")], [])).delete_pod("gone", uid="x") is False


def test_failed_kubectl_raises_and_failed_pod_is_not_ready():
    with pytest.raises(RuntimeError, match="boom"):
        Kube("/kc", "ns", run=fake_run([(1, "")], [])).kubectl("get", "pods")
    failed = json.dumps({"metadata": {"uid": "u"}, "status": {"phase": "Failed"}})
    with pytest.raises(RuntimeError, match="failed"):
        Kube("/kc", "ns", run=fake_run([(0, failed)], [])).is_ready("s0")
