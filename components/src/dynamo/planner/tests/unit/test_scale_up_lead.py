# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scale-up lead time: a step lands only after image pull, model load and
engine init, so a long lead time sizes SLA scale-ups to the estimates.

Nebius (2026-12-03): with TTFT estimated at 120 s against a 3 s SLA the
Planner asked for 1->2, and each further step would have cost another
18-23 minute startup.
"""

import pytest

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import (
    EngineCapabilities,
    WorkerCapabilities,
    WorkerCounts,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def _state(lead=0.0, budget=16):
    config = PlannerConfig(
        mode="agg",
        optimization_target="load",
        served_model_name="test",
        decode_scale_up_kv_rate=80,
        decode_scale_down_kv_rate=20,
        min_gpu_budget=-1,
        max_gpu_budget=budget,
        scale_up_lead_seconds=lead,
    )
    caps = EngineCapabilities(
        num_gpu=4, max_num_batched_tokens=8192, max_kv_tokens=1000
    )
    return PlannerScalingState(config, WorkerCapabilities(decode=caps))


def _decide(state, estimates, workers=1):
    return state._scale_decision(
        estimates, 3000.0, workers, "agg TTFT", 1, can_scale_down=False
    )


@pytest.mark.parametrize(
    ("lead", "estimates", "workers", "expected"),
    [
        (0.0, [120000.0], 1, 2),  # no lead time: one replica per step
        (600.0, [120000.0], 1, 40),  # sized to the estimate
        # the summed estimates size it: 13 s of backlog latency over a 3 s SLA
        (600.0, [4000.0, 9000.0], 2, 5),
        # a fresh replica's low estimate does not shrink the step (GPU check 2:
        # min-based sizing gave 3)
        (600.0, [3500.0, 7000.0, 8000.0], 3, 7),
        # S007: a fallback estimate per data-parallel rank (2 replicas x DP4) sizes
        # the same as one per replica
        (600.0, [4000.0] * 4 + [9000.0] * 4, 2, 5),
        (600.0, [3100.0], 1, 2),  # never less than one more
    ],
)
def test_long_lead_time_sizes_the_scale_up(lead, estimates, workers, expected):
    assert _decide(_state(lead), estimates, workers) == expected


def _counts(ready, pending):
    return WorkerCounts(
        ready_num_decode=ready,
        decode_scaling_in_progress=bool(pending),
        pending_num_decode=pending,
    )


def test_observed_scale_up_raises_the_lead_time():
    state = _state()
    state.observe_clock(100.0)
    state.observe_worker_counts(_counts(1, 1))
    state.observe_clock(400.0)
    state.observe_worker_counts(_counts(1, 1))
    state.observe_clock(640.0)
    state.observe_worker_counts(_counts(2, 0))
    assert state._scale_up_lead_s() == 540.0
    assert _decide(state, [12000.0]) == 4


def test_unverified_tick_does_not_restart_the_timer():
    # S038: a new DGD generation (the other pool's write) hides pending for
    # a tick while the pool is still scaling.
    state = _state()
    for now, ready, pending, scaling in (
        (100.0, 1, 1, True),
        (430.0, 1, 0, True),
        (445.0, 1, 1, True),
        (640.0, 2, 0, False),
    ):
        state.observe_clock(now)
        state.observe_worker_counts(
            WorkerCounts(
                ready_num_decode=ready,
                decode_scaling_in_progress=scaling,
                pending_num_decode=pending,
            )
        )
    assert state._scale_up_lead_s() == 540.0


def test_cancelled_startup_is_not_timed():
    state = _state()
    state.observe_clock(0.0)
    state.observe_worker_counts(_counts(1, 1))
    state.observe_clock(900.0)
    state.observe_worker_counts(_counts(1, 0))
    assert state._scale_up_lead_s() == 0.0


def test_configured_lead_time_is_a_floor():
    state = _state(lead=1200.0)
    state.observe_clock(0.0)
    state.observe_worker_counts(_counts(1, 1))
    state.observe_clock(300.0)
    state.observe_worker_counts(_counts(2, 0))
    assert state._scale_up_lead_s() == 1200.0


# S033: with no GPU ceiling nothing bounds a lead-sized step; it stays one
# replica. With one, the budget clamp bounds it (TP4 workers, 16 GPUs).
@pytest.mark.parametrize(("budget", "expected"), [(-1, 2), (16, 4)])
def test_lead_sized_step_needs_a_gpu_ceiling(budget, expected):
    state = _state(600.0, budget)
    desired = _decide(state, [120000.0])
    assert state._budget_clamp(desired, 4, 1) == expected


def test_a_pool_is_timed_without_its_peers_startup():
    # S040: the connector reports one deployment-wide scaling flag. Prefill
    # starts at 100 and is Ready at 200; decode stays pending until it is
    # cancelled at 1000.
    state = _state()
    for now, p_ready, p_pending, d_pending, d_ready in (
        (100.0, 1, 1, 0, 1),
        (180.0, 1, 1, 1, 1),
        (200.0, 2, 0, 1, 1),
        (1000.0, 2, 0, 0, 1),
    ):
        state.observe_clock(now)
        scaling = bool(p_pending or d_pending)
        state.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=p_ready,
                pending_num_prefill=p_pending,
                prefill_scaling_in_progress=scaling,
                ready_num_decode=d_ready,
                pending_num_decode=d_pending,
                decode_scaling_in_progress=scaling,
            )
        )
    assert state._scale_up_lead_s() == 100.0


def test_unverified_tick_after_one_of_two_replicas_does_not_split_the_sample():
    # S042: two replicas start at 100; one is Ready at 200 during a tick
    # that cannot see pending; the other is Ready at 700.
    state = _state()
    for now, ready, pending, scaling in (
        (100.0, 1, 2, True),
        (200.0, 2, 0, True),
        (215.0, 2, 1, True),
        (700.0, 3, 0, False),
    ):
        state.observe_clock(now)
        state.observe_worker_counts(
            WorkerCounts(
                ready_num_decode=ready,
                decode_scaling_in_progress=scaling,
                pending_num_decode=pending,
            )
        )
    assert state._scale_up_lead_s() == 600.0


def test_partially_cancelled_startup_ends_when_its_pool_settles():
    # S043: prefill 1 -> 3 at 100; one replica Ready at 200 while the other
    # is cancelled; decode keeps the deployment scaling until 1000.
    state = _state()
    for now, p_ready, p_pending, d_pending in (
        (100.0, 1, 2, 1),
        (200.0, 2, 0, 1),
        (1000.0, 2, 0, 0),
    ):
        state.observe_clock(now)
        scaling = bool(p_pending or d_pending)
        state.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=p_ready,
                pending_num_prefill=p_pending,
                prefill_scaling_in_progress=scaling,
                ready_num_decode=1,
                pending_num_decode=d_pending,
                decode_scaling_in_progress=scaling,
            )
        )
    assert state._scale_up_lead_s() == 100.0


def test_restart_after_a_full_cancellation_is_timed_from_the_restart():
    # S044: prefill 1 -> 2 at 100 is cancelled (the Planner decides 1); at 300
    # it is back at 1 Ready while decode keeps the deployment scaling; it
    # restarts at 700 and is Ready at 800.
    from dynamo.planner.core.types import ScalingDecision

    state = _state()

    def observe(now, p_ready, p_pending):
        state.observe_clock(now)
        state.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=p_ready,
                pending_num_prefill=p_pending,
                prefill_scaling_in_progress=True,
                ready_num_decode=1,
                pending_num_decode=1,
                decode_scaling_in_progress=True,
            )
        )

    observe(100.0, 1, 1)
    state._note_startup_decision(ScalingDecision(num_prefill=1, num_decode=None))
    observe(300.0, 1, 0)
    state._note_startup_decision(ScalingDecision(num_prefill=2, num_decode=None))
    observe(700.0, 1, 1)
    observe(800.0, 2, 0)
    assert state._scale_up_lead_s() == 100.0


def test_held_cancellation_does_not_reset_the_startup():
    # S045: the cancellation decided at 100 is never written (unobserved
    # generation), and the same gap hides pending at 300; pending returns at
    # 315 with no new scale-up and the replica is Ready at 700.
    from dynamo.planner.core.types import ScalingDecision

    state = _state()
    for now, ready, pending in (
        (100.0, 1, 1),
        (300.0, 1, 0),
        (315.0, 1, 1),
        (700.0, 2, 0),
    ):
        if now == 300.0:
            state._note_startup_decision(
                ScalingDecision(num_prefill=1, num_decode=None)
            )
        state.observe_clock(now)
        state.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=ready,
                pending_num_prefill=pending,
                prefill_scaling_in_progress=now < 700.0,
                ready_num_decode=1,
                pending_num_decode=0,
                decode_scaling_in_progress=now < 700.0,
            )
        )
    assert state._scale_up_lead_s() == 600.0


def test_held_cancellation_whose_replica_turns_ready_in_a_gap_is_timed():
    # S046: cancellation decided at 100 is held; gaps hide pending at 300 and
    # 690; the first verified tick at 700 already sees the replica Ready.
    from dynamo.planner.core.types import ScalingDecision

    state = _state()
    for now, ready, pending in (
        (100.0, 1, 1),
        (300.0, 1, 0),
        (690.0, 1, 0),
        (700.0, 2, 0),
    ):
        if now == 300.0:
            state._note_startup_decision(
                ScalingDecision(num_prefill=1, num_decode=None)
            )
        state.observe_clock(now)
        state.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=ready,
                pending_num_prefill=pending,
                prefill_scaling_in_progress=now < 700.0,
                ready_num_decode=1,
                pending_num_decode=0,
                decode_scaling_in_progress=now < 700.0,
            )
        )
    assert state._scale_up_lead_s() == 600.0


def test_held_two_replica_startup_waits_for_both_replicas():
    # S047: two pending at 100; held cancellation; the first replica is Ready
    # on an unverified tick at 205, the second at 700.
    from dynamo.planner.core.types import ScalingDecision

    state = _state()
    for now, ready, pending in (
        (100.0, 1, 2),
        (200.0, 1, 0),
        (205.0, 2, 0),
        (690.0, 2, 0),
        (700.0, 3, 0),
    ):
        if now == 200.0:
            state._note_startup_decision(
                ScalingDecision(num_prefill=1, num_decode=None)
            )
        state.observe_clock(now)
        state.observe_worker_counts(
            WorkerCounts(
                ready_num_prefill=ready,
                pending_num_prefill=pending,
                prefill_scaling_in_progress=now < 700.0,
                ready_num_decode=1,
                pending_num_decode=0,
                decode_scaling_in_progress=now < 700.0,
            )
        )
    assert state._scale_up_lead_s() == 600.0


# GPU check 2 (2026-12-07 23:39:01Z): TTFT asked for 3 workers and ITL for 6,
# and the aggregated pool took 3. The shared pool needs the larger step.
@pytest.mark.parametrize(
    ("ttft", "itl", "expected"),
    [(3, 6, 6), (6, 3, 6), (3, 2, 3), (2, 4, 4), (None, 5, 5)],
)
def test_agg_pool_takes_the_larger_scale_up(ttft, itl, expected):
    from dynamo.planner.tests.scaling_stubs import StubFleet

    fleet = StubFleet("agg", decode=2)
    fleet.st._agg_prefill_scaling = lambda stats, n, _: ttft
    fleet.st._agg_decode_scaling = lambda stats, n: itl
    assert fleet.tick().decision == (None, expected)
