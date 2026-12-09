# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive Planner's real load predictor over a trace.

Each adjustment interval, Planner observes the mean load of the interval that
just ended, adds it to the predictor (``add_data_point``), and asks for the
next interval (``predict_next``). The predictor classes and their default
settings are imported from ``dynamo.planner``, not reimplemented.

Planner is warmed the way ``load_predictor_warmup_trace`` does it
(``BuiltinLoadPredict.warm_from_observations``): the first ``warmup_s`` of the
trace is added with ``add_data_point``, then ``reset_idle_skip`` is called, so
the first ``predict_next`` fits on the whole warmup history. Without warmup,
the default ARIMA fits once on its first 5 points; on a diurnal trace that
selects order (0, 0, 0) and forecasts the long-run mean (decision D009).

For interval ``k`` (decided at ``k * interval_s`` using data up to then):

* ``desired[k] = max(1, ceil(forecast / utilization))``: Planner's
  ``_replicas_for`` with ``throughput_target_utilization`` and per-replica SLA
  throughput normalized to 1 (``core/throughput_scaling.py``).
* ``min_serving[k] = ceil(max(forecast, last observed) / floor_utilization)``:
  the floor Planner would publish for arm C, i.e. demand plus SLO headroom
  (requirements v3, section 6.1). Taking the max with the last observation
  covers a startup horizon longer than one interval without reaching into
  predictor internals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from dynamo.planner.config.defaults import SLAPlannerDefaults
from dynamo.planner.core.load.predictors import LOAD_PREDICTORS


@dataclass(frozen=True)
class PlannerSeries:
    interval_s: float
    observed: np.ndarray  # mean load of interval k-1, seen at the start of k
    forecast: np.ndarray  # forecast for interval k, made at its start
    desired: np.ndarray
    min_serving: np.ndarray

    def index(self, t: float) -> int:
        return min(int(t // self.interval_s), len(self.desired) - 1)


def default_predictor_config() -> SimpleNamespace:
    """The predictor-relevant fields of PlannerConfig at their defaults."""
    d = SLAPlannerDefaults
    return SimpleNamespace(
        load_predictor=d.load_predictor,
        load_predictor_log1p=d.load_predictor_log1p,
        throughput_adjustment_interval_seconds=d.throughput_adjustment_interval_seconds,
        prophet_window_size=d.prophet_window_size,
        kalman_q_level=d.kalman_q_level,
        kalman_q_trend=d.kalman_q_trend,
        kalman_r=d.kalman_r,
        kalman_min_points=d.kalman_min_points,
    )


def planner_series(
    load: np.ndarray,
    tick_s: float,
    predictor: str | None = None,
    interval_s: float | None = None,
    warmup_s: float = 86_400.0,
    utilization: float = 0.8,
    floor_utilization: float = 0.9,
) -> PlannerSeries:
    cfg = default_predictor_config()
    name = predictor or cfg.load_predictor
    interval = float(interval_s or cfg.throughput_adjustment_interval_seconds)
    per = int(round(interval / tick_s))
    if per < 1 or abs(per * tick_s - interval) > 1e-9:
        raise ValueError("interval must be a whole number of ticks")
    model = LOAD_PREDICTORS[name](cfg)  # type: ignore[arg-type]

    n = len(load) // per
    observed = np.zeros(n)
    forecast = np.zeros(n)
    means = load[: n * per].reshape(n, per).mean(axis=1)
    warm = min(n - 1, int(warmup_s // interval))
    # Warmup intervals: Planner is not acting yet; treat the forecast as perfect.
    forecast[: warm + 1] = means[: warm + 1]
    observed[0] = means[0]
    observed[1 : warm + 1] = means[:warm]
    for k in range(warm):
        model.add_data_point(float(means[k]))
    if hasattr(model, "reset_idle_skip"):
        model.reset_idle_skip()
    for k in range(max(1, warm), n):
        obs = float(means[k - 1])
        if k > warm or warm == 0:
            model.add_data_point(obs)
        observed[k] = obs
        forecast[k] = max(0.0, float(model.predict_next()))
    desired = np.maximum(1, np.ceil(forecast / utilization)).astype(int)
    min_serving = np.ceil(np.maximum(forecast, observed) / floor_utilization).astype(
        int
    )
    return PlannerSeries(interval, observed, forecast, desired, min_serving)


def forecast_error(series: PlannerSeries) -> float:
    """Mean absolute percentage error of the forecast vs the next observation."""
    pred, actual = series.forecast[1:-1], series.observed[2:]
    mask = actual > 0
    return (
        float(np.mean(np.abs(pred[mask] - actual[mask]) / actual[mask]))
        if mask.any()
        else math.nan
    )
