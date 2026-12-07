# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nebius (2026-12-03): a decode scale-up stayed Pending (Insufficient
nvidia.com/gpu) for 8.5 minutes while the Planner logged "current decode=2"
and held. Capacity must count only Ready replicas, and the stall must be named.
"""

import pytest

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.startup_watch import StartupWatch
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    WorkerCapabilities,
    WorkerCounts,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def _agg_state():
    config = PlannerConfig(
        mode="agg",
        optimization_target="load",
        served_model_name="test",
        decode_scale_up_kv_rate=80,
        decode_scale_down_kv_rate=20,
        min_gpu_budget=-1,
        max_gpu_budget=-1,
    )
    caps = EngineCapabilities(
        num_gpu=1, max_num_batched_tokens=1024, max_kv_tokens=1000
    )
    return PlannerScalingState(config, WorkerCapabilities(decode=caps))


def _obs(kv):
    return FpmObservations(
        decode={
            ("d0", 0): ForwardPassMetrics(
                worker_id="d0",
                scheduled_requests=ScheduledRequestMetrics(sum_decode_kv_tokens=kv),
            )
        }
    )


def _pending_decode(ready=1, pending=1):
    return WorkerCounts(
        ready_num_prefill=0,
        ready_num_decode=ready,
        prefill_scaling_in_progress=True,
        decode_scaling_in_progress=True,
        pending_num_decode=pending,
    )


def test_stalled_startup_is_reported_with_the_ready_count():
    watch = StartupWatch(warn_after_s=600, repeat_s=300)
    assert watch.observe(_pending_decode(), 0) == []
    assert watch.observe(_pending_decode(), 599) == []

    [warning] = watch.observe(_pending_decode(), 600)
    assert warning.startswith("decode: 1 requested replica(s) not Ready after 600 s")
    assert "only the 1 Ready replica(s)" in warning

    assert watch.observe(_pending_decode(), 899) == []
    assert len(watch.observe(_pending_decode(), 900)) == 1


def test_startup_watch_resets_when_the_replica_becomes_ready():
    watch = StartupWatch(warn_after_s=600, repeat_s=300)
    watch.observe(_pending_decode(), 0)
    assert watch.observe(_pending_decode(ready=2, pending=0), 500) == []
    assert watch.observe(_pending_decode(), 700) == []
    assert len(watch.observe(_pending_decode(), 1300)) == 1


def test_load_decision_counts_only_ready_replicas_during_startup():
    # One Ready, one Pending decode replica under a scale-up signal: the
    # decision sees one worker and must not treat the Pending one as capacity
    # to scale down against.
    state = _agg_state()
    state.observe_worker_counts(_pending_decode())
    assert state._num_d_workers == 1
    assert state.advance_load(_obs(kv=950)) is None
