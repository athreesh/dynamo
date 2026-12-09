# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Planner publishing of the paced-rollout floor (requirements §6.1)."""

import json
import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock, patch

import pytest
from kubernetes.client import ApiException

from dynamo.planner.config.defaults import SubComponentType, TargetReplica
from dynamo.planner.connectors.kubernetes import KubernetesConnector
from dynamo.planner.connectors.rollout_pacing import (
    ROLLOUT_PACING_ANNOTATION,
    ROLLOUT_PACING_DECISION_ANNOTATION,
    decision_payload,
    paced_rollout_generation,
    publish_rollout_floors,
)
from dynamo.planner.environment.base import PlannerEnvironmentImpl

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

NOW = datetime(2026, 12, 10, 4, 0, 0, tzinfo=timezone.utc)


def _dgd(generation=4, pacing="planner", phase="InProgress"):
    annotations = {ROLLOUT_PACING_ANNOTATION: pacing} if pacing else {}
    status = {"rollingUpdate": {"phase": phase}} if phase else {}
    return {
        "metadata": {
            "name": "graph",
            "generation": generation,
            "annotations": annotations,
        },
        "spec": {
            "components": [
                {"name": "decode", "type": "decode", "scalingAdapter": {}},
                {"name": "prefill", "type": "prefill"},
            ]
        },
        "status": status,
    }


class FakeAdapterAPI:
    """Serves a sequence of DGD reads and fails the first ``conflicts`` CAS writes."""

    def __init__(self, deployments, conflicts=0, status=422):
        self.deployments = list(deployments)
        self.conflicts = conflicts
        self.status = status
        self.adapter_reads = 0
        self.patches = []

    def get_graph_deployment(self, name):
        if len(self.deployments) > 1:
            return self.deployments.pop(0)
        return self.deployments[0]

    def get_service_scaling_adapter(self, name, service):
        self.adapter_reads += 1
        return {"metadata": {"resourceVersion": str(self.adapter_reads)}}

    def patch_scaling_adapter_annotation(self, name, service, key, value, *, adapter):
        if self.conflicts:
            self.conflicts -= 1
            raise ApiException(status=self.status)
        self.patches.append((service, key, json.loads(value), adapter))


@pytest.mark.parametrize(
    "deployment, expected",
    [
        (_dgd(), 4),
        (_dgd(pacing=None), None),
        (_dgd(pacing="static"), None),
        (_dgd(phase="Pending"), None),
        (_dgd(phase="Completed"), None),
        (_dgd(phase=None), None),
    ],
    ids=["opted-in-in-progress", "no-opt-in", "other-mode", "pending", "done", "none"],
)
def test_publishes_only_for_an_opted_in_rollout_in_progress(deployment, expected):
    assert paced_rollout_generation(deployment) == expected


def test_payload_matches_the_operator_decision():
    payload = json.loads(decision_payload(8, 4, NOW, 180, "planner-a"))
    assert payload == {
        "minServing": 8,
        "dgdGeneration": 4,
        "expiresAt": "2026-12-10T04:09:00Z",  # three 180 s intervals
        "writer": "planner-a",
    }


def test_publish_writes_the_decision_bound_to_the_read_generation():
    api = FakeAdapterAPI([_dgd(generation=4)])
    published = publish_rollout_floors(
        api, "graph", {"decode": 8}, 4, 180, "planner-a", now=lambda: NOW
    )
    assert published == ["decode"]
    service, key, payload, adapter = api.patches[0]
    assert (service, key) == ("decode", ROLLOUT_PACING_DECISION_ANNOTATION)
    assert payload["minServing"] == 8 and payload["dgdGeneration"] == 4
    assert adapter == {"metadata": {"resourceVersion": "1"}}


@pytest.mark.parametrize(
    "status", [422, 409], ids=["failed-resourceVersion-test", "conflict"]
)
def test_cas_conflict_retries_against_a_fresh_adapter_read(status):
    api = FakeAdapterAPI([_dgd(generation=4)], conflicts=1, status=status)
    published = publish_rollout_floors(
        api, "graph", {"decode": 8}, 4, 180, "planner-a", now=lambda: NOW
    )
    assert published == ["decode"]
    assert api.adapter_reads == 2
    _, _, payload, adapter = api.patches[0]
    assert payload["dgdGeneration"] == 4
    assert adapter["metadata"]["resourceVersion"] == "2"


def test_s011_a_dgd_edit_during_a_retry_abandons_the_floor():
    # The floor was computed for generation 4; after the edit it means nothing.
    api = FakeAdapterAPI([_dgd(generation=4), _dgd(generation=5)], conflicts=1)
    assert publish_rollout_floors(api, "graph", {"decode": 8}, 4, 180, "w") == []
    assert api.patches == []


def test_a_floor_for_an_older_generation_is_never_written():
    api = FakeAdapterAPI([_dgd(generation=5)])
    assert publish_rollout_floors(api, "graph", {"decode": 8}, 4, 180, "w") == []
    assert api.adapter_reads == 0


def test_other_api_errors_are_not_retried():
    api = FakeAdapterAPI([_dgd()], conflicts=1, status=403)
    with pytest.raises(ApiException):
        publish_rollout_floors(api, "graph", {"decode": 8}, 4, 180, "planner-a")
    assert api.adapter_reads == 1


def test_cas_conflicts_exhaust_and_raise():
    api = FakeAdapterAPI([_dgd()], conflicts=3)
    with pytest.raises(ApiException):
        publish_rollout_floors(api, "graph", {"decode": 8}, 4, 180, "planner-a")
    assert api.patches == []


def test_a_rollout_that_ends_during_a_retry_stops_publishing():
    api = FakeAdapterAPI([_dgd(), _dgd(phase="Completed")], conflicts=1)
    assert publish_rollout_floors(api, "graph", {"decode": 8}, 4, 180, "w") == []
    assert api.patches == []


@pytest.fixture
def connector(monkeypatch):
    kube_api = Mock()
    monkeypatch.setattr(
        "dynamo.planner.connectors.kubernetes.KubernetesAPI",
        Mock(return_value=kube_api),
    )
    with patch.dict(os.environ, {"DYN_PARENT_DGD_K8S_NAME": "graph"}):
        return KubernetesConnector("test-dynamo-namespace")


def test_connector_publishes_targets_of_adapter_scaled_workers(connector):
    connector.kube_api.get_graph_deployment.return_value = _dgd()
    connector.kube_api.get_service_scaling_adapter.return_value = {
        "metadata": {"resourceVersion": "7"}
    }
    targets = [
        TargetReplica(sub_component_type=SubComponentType.DECODE, desired_replicas=8),
        TargetReplica(sub_component_type=SubComponentType.PREFILL, desired_replicas=3),
    ]
    assert connector.publish_rollout_floors(targets, 180) == ["decode"]
    (call,) = connector.kube_api.patch_scaling_adapter_annotation.call_args_list
    assert call.args[:3] == ("graph", "decode", ROLLOUT_PACING_DECISION_ANNOTATION)
    payload = json.loads(call.args[3])
    assert payload["minServing"] == 8
    assert payload["writer"].startswith("planner-")


def test_connector_publishes_nothing_without_opt_in(connector):
    connector.kube_api.get_graph_deployment.return_value = _dgd(pacing=None)
    targets = [
        TargetReplica(sub_component_type=SubComponentType.DECODE, desired_replicas=8)
    ]
    assert connector.publish_rollout_floors(targets, 180) == []
    connector.kube_api.patch_scaling_adapter_annotation.assert_not_called()


@pytest.mark.asyncio
async def test_apply_scaling_publishes_first_and_a_failure_does_not_block_scaling():
    environment = PlannerEnvironmentImpl.__new__(PlannerEnvironmentImpl)
    environment.config = Mock(throughput_adjustment_interval_seconds=60)
    calls = []
    environment.controller = Mock()
    environment.controller.publish_rollout_floors = Mock(
        side_effect=lambda targets, interval: (
            calls.append(("publish", interval)),
            1 / 0,
        )
    )
    environment.controller.set_component_replicas = AsyncMock(
        side_effect=lambda targets, blocking: calls.append(("scale", blocking))
    )
    targets = [
        TargetReplica(sub_component_type=SubComponentType.DECODE, desired_replicas=8)
    ]
    await environment.apply_scaling(targets, blocking=True)
    assert calls == [("publish", 60), ("scale", True)]
