# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from benchmarks.gpu_lending.k8s import pods


def container(pod):
    return pod["spec"]["containers"][0]


def env(pod):
    return {e["name"]: e["value"] for e in container(pod)["env"]}


def test_cold_pod_serves_immediately():
    pod = pods.serving_pod("s0", "ns", role="serving", model_path="/hf-cache/m", engine_args={"max_model_len": 8192})
    assert json.loads(container(pod)["args"][0]) == {"model": "/hf-cache/m", "max_model_len": 8192}
    assert "LENDING_CHECKPOINT" not in env(pod) and "annotations" not in pod["metadata"]
    assert container(pod)["readinessProbe"]["exec"]["command"][-1].endswith(pods.SERVING_READY)
    assert container(pod)["resources"]["limits"] == {"nvidia.com/gpu": "1"}


def test_checkpoint_source_parks_for_capture():
    pod = pods.serving_pod("src", "ns", role="source", model_path="/hf-cache/m", checkpoint=True)
    assert env(pod)["LENDING_CHECKPOINT"] == "1"
    assert container(pod)["readinessProbe"]["exec"]["command"][-1].endswith(pods.READY_FOR_SNAPSHOT)


def test_restored_pod_takes_everything_from_the_snapshot():
    pod = pods.serving_pod("r0", "ns", role="serving", restore_from="snap")
    assert pod["metadata"]["annotations"] == {pods.RESTORE_ANNOTATION: "snap"}
    assert "args" not in container(pod) and "LENDING_CHECKPOINT" not in env(pod)
    with pytest.raises(ValueError):
        pods.serving_pod("r0", "ns", role="serving", restore_from="snap", model_path="/m")
    with pytest.raises(ValueError):
        pods.serving_pod("r0", "ns", role="serving")


def test_node_name_binds_the_pod_without_the_scheduler():
    pinned = pods.serving_pod("r0", "ns", role="serving", restore_from="snap", node_name="node-a")
    assert pinned["spec"]["nodeName"] == "node-a"
    assert "nodeName" not in pods.serving_pod("r0", "ns", role="serving", restore_from="snap")["spec"]
