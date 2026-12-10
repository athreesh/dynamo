# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Planner publishing of the paced-rollout floor (requirements §6.1)."""

import asyncio
import json
import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock, patch

import pytest
from kubernetes.client import ApiException

from dynamo.planner.config.defaults import PoolDemand, SubComponentType
from dynamo.planner.connectors.kubernetes import KubernetesConnector
from dynamo.planner.connectors.rollout_pacing import (
    ROLLOUT_PACING_ANNOTATION,
    ROLLOUT_PACING_DECISION_ANNOTATION,
    ROLLOUT_PACING_FLOOR_UTILIZATION_ANNOTATION,
    decision_payload,
    paced_rollout_generation,
    publish_rollout_floors,
)
from dynamo.planner.core.base import NativePlannerBase
from dynamo.planner.core.types import (
    PlannerEffects,
    ScheduledTick,
    TickDiagnostics,
    TickInput,
    TrafficObservation,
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


def _demand(component, replicas):
    return PoolDemand(sub_component_type=component, replicas=replicas)


@pytest.mark.parametrize(
    "annotation,expected",
    [(None, 5), ("0.8", 6), ("1e-320", 2**31 - 1), ("0", 5), ("1.5", 5), ("x", 5)],
)
def test_connector_sizes_the_floor_at_the_dgd_floor_utilization(
    connector, annotation, expected
):
    """ceil(4.4/0.9)=5, ceil(4.4/0.8)=6; an invalid value uses the 0.9 default."""
    deployment = _dgd()
    if annotation is not None:
        deployment["metadata"]["annotations"][
            ROLLOUT_PACING_FLOOR_UTILIZATION_ANNOTATION
        ] = annotation
    connector.kube_api.get_graph_deployment.return_value = deployment
    connector.kube_api.get_service_scaling_adapter.return_value = {
        "metadata": {"resourceVersion": "7"}
    }
    demands = [
        _demand(SubComponentType.DECODE, 4.4),
        _demand(SubComponentType.PREFILL, 2.2),
    ]
    assert connector.publish_rollout_floors(demands, 180) == ["decode"]
    (call,) = connector.kube_api.patch_scaling_adapter_annotation.call_args_list
    assert call.args[:3] == ("graph", "decode", ROLLOUT_PACING_DECISION_ANNOTATION)
    payload = json.loads(call.args[3])
    assert payload["minServing"] == expected
    assert payload["writer"].startswith("planner-")


def test_connector_publishes_nothing_without_opt_in(connector):
    connector.kube_api.get_graph_deployment.return_value = _dgd(pacing=None)
    assert (
        connector.publish_rollout_floors([_demand(SubComponentType.DECODE, 4)], 1) == []
    )
    connector.kube_api.patch_scaling_adapter_annotation.assert_not_called()


def _planner(advisory=False):
    planner = Mock(require_prefill=False, require_decode=True)
    planner.config.advisory = advisory
    planner._required_worker_info.return_value = Mock(k8s_name="decode")
    return planner


def _tick(num_req=600.0, predicted=480.0, engine_rps=2.0):
    """A 60 s tick: 10 rps observed, 8 rps predicted, 2 rps per replica."""
    traffic = TrafficObservation(duration_s=60.0, num_req=num_req, isl=1.0, osl=1.0)
    diagnostics = TickDiagnostics(
        predicted_num_req=predicted,
        engine_rps_prefill=engine_rps,
        engine_rps_decode=engine_rps,
    )
    return TickInput(now_s=0.0, traffic=traffic), diagnostics


@pytest.mark.parametrize(
    "tick,expected",
    [
        (_tick(), 5.0),  # observed above the forecast: max(10, 8) / 2
        (_tick(num_req=300.0), 4.0),  # forecast above observed: max(5, 8) / 2
    ],
)
def test_tick_publishes_unrounded_demand_of_the_larger_of_forecast_and_observed(
    tick, expected
):
    planner = _planner()
    NativePlannerBase._publish_rollout_floors(planner, *tick)
    (demand,) = planner.environment.publish_rollout_floors.call_args.args[0]
    assert demand.sub_component_type == SubComponentType.DECODE
    assert demand.component_name == "decode"
    assert demand.replicas == expected


@pytest.mark.parametrize(
    "planner,tick",
    [
        (_planner(advisory=True), _tick()),
        (_planner(), _tick(predicted=None)),  # no forecast this tick
        (_planner(), _tick(engine_rps=None)),  # the perf model did not size the pool
        (_planner(), (TickInput(now_s=0.0), _tick()[1])),  # no traffic observation
    ],
)
def test_tick_publishes_nothing_without_a_sized_demand(planner, tick):
    NativePlannerBase._publish_rollout_floors(planner, *tick)
    planner.environment.publish_rollout_floors.assert_not_called()


def test_a_publish_failure_does_not_reach_the_tick():
    planner = _planner()
    planner.environment.publish_rollout_floors.side_effect = ApiException(status=500)
    NativePlannerBase._publish_rollout_floors(planner, *_tick())
    planner.environment.publish_rollout_floors.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("throughput_tick", [True, False])
async def test_every_throughput_tick_publishes_before_it_submits_scaling(
    throughput_tick,
):
    tick_input, diagnostics = _tick()
    planner = Mock(_live_retune=None, _config_lock=asyncio.Lock())
    planner._refresh_and_update_capabilities = AsyncMock()
    planner._observe_tick = AsyncMock(return_value=tick_input)
    planner._submit_effects = AsyncMock()
    planner._should_emit_tick_diagnostics.return_value = False
    engine = Mock()
    engine.tick = AsyncMock(
        return_value=PlannerEffects(
            next_tick=ScheduledTick(at_s=60.0), diagnostics=diagnostics
        )
    )
    tick = ScheduledTick(at_s=0.0, run_throughput_scaling=throughput_tick)
    await NativePlannerBase._run_one_tick(planner, engine, tick)
    steps = [c[0] for c in planner.method_calls]
    if throughput_tick:
        planner._publish_rollout_floors.assert_called_once_with(tick_input, diagnostics)
        assert steps.index("_publish_rollout_floors") < steps.index("_submit_effects")
    else:
        planner._publish_rollout_floors.assert_not_called()


def test_environment_publishes_through_the_connector_at_the_throughput_interval():
    environment = PlannerEnvironmentImpl.__new__(PlannerEnvironmentImpl)
    environment.config = Mock(throughput_adjustment_interval_seconds=60)
    environment.controller = Mock()
    demands = [_demand(SubComponentType.DECODE, 4.4)]
    environment.publish_rollout_floors(demands)
    environment.controller.publish_rollout_floors.assert_called_once_with(demands, 60)
