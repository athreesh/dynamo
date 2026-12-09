# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Traces, the Planner driver and the engine's metrics."""

import math

import numpy as np
import pytest

from dynamo.planner.core.load.predictors import ARIMAPredictor
from dynamo.planner.sim.rollout_pacing import planner_driver
from dynamo.planner.sim.rollout_pacing.engine import Arm, baseline, simulate
from dynamo.planner.sim.rollout_pacing.fleet import FleetConfig
from dynamo.planner.sim.rollout_pacing.planner_driver import (
    PlannerSeries,
    planner_series,
)
from dynamo.planner.sim.rollout_pacing.traces import TraceSpec, make_trace

pytestmark = [
    pytest.mark.planner,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


def test_diurnal_trace_shape_and_determinism():
    spec = TraceSpec("diurnal", 3, noise_cv=0.0)
    load = make_trace(spec, peak=12, seed=1, tick_s=60)
    assert len(load) == 3 * 1440
    day = load[:1440]
    assert day.max() == pytest.approx(12, rel=1e-6)
    assert day.max() / day.min() == pytest.approx(3, rel=1e-3)
    assert int(np.argmax(day)) == 15 * 60  # peak at 15:00
    assert np.array_equal(
        make_trace(TraceSpec("bursty", 3, 4), 8, 7),
        make_trace(TraceSpec("bursty", 3, 4), 8, 7),
    )


def test_planner_driver_uses_planner_defaults():
    cfg = planner_driver.default_predictor_config()
    assert cfg.load_predictor == "arima"
    assert cfg.throughput_adjustment_interval_seconds == 180
    model = planner_driver.LOAD_PREDICTORS[cfg.load_predictor](cfg)
    assert isinstance(model, ARIMAPredictor)


def test_planner_series_sizing():
    load = np.full(3 * 8640, 8.0)
    s = planner_series(
        load, 10.0, predictor="constant", utilization=0.8, floor_utilization=0.9
    )
    k = 600
    assert s.forecast[k] == pytest.approx(8.0)
    assert s.desired[k] == math.ceil(8 / 0.8)  # Planner's ceil(demand / utilization)
    assert s.min_serving[k] == math.ceil(8 / 0.9)


def _flat_series(n_intervals, desired, min_serving, load_value):
    ones = np.ones(n_intervals)
    return PlannerSeries(
        180.0,
        ones * load_value,
        ones * load_value,
        (ones * desired).astype(int),
        (ones * min_serving).astype(int),
    )


def test_engine_counts_induced_breaches_tick_by_tick():
    # Load 7.5 on desired 8: static 25%/25% drops to 6 ready (breach); the
    # floor of 8 (capped at desired) never drops below 8 (no breach).
    load = np.full(3 * 8640, 7.5)
    series = _flat_series(3 * 480, desired=8, min_serving=8, load_value=7.5)
    cfg = FleetConfig(startup_s=300, gpu_cap=None, terminate_s=30, tick_s=10)
    start, window = 86_400.0, 6 * 3600.0
    base = baseline(load, series, cfg, start, window)
    assert (base == 8).all()
    static = simulate(load, series, cfg, Arm("A", "25%", "25%"), start, window, base)
    paced = simulate(
        load, series, cfg, Arm("C", "25%", "25%", paced=True), start, window, base
    )
    assert static.baseline_sla_min == 0 and static.induced_sla_min == static.sla_min > 0
    assert paced.sla_min == 0 and paced.completed and static.completed
    assert paced.completion_min > static.completion_min
    assert paced.floor_limited_min > 0 and static.floor_limited_min == 0
