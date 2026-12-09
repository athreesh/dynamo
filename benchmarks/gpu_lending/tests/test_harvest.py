# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from benchmarks.gpu_lending.harvest.cli import load_demand
from benchmarks.gpu_lending.harvest.controller import HoldController, hold_series
from benchmarks.gpu_lending.harvest.demand import concurrency, scale_to_pool
from benchmarks.gpu_lending.harvest.leases import available, lease_runs, productive_seconds, summarize


def test_subsecond_request_occupies_one_bin():
    assert concurrency([0.2], [0.2], horizon_s=3).tolist() == [1, 0, 0]


def test_integer_end_is_exclusive():
    assert concurrency([1.0], [2.0], horizon_s=5).tolist() == [0, 1, 1, 0, 0]


def test_zero_length_request_still_counts_once():
    assert concurrency([2.0], [0.0], horizon_s=4).tolist() == [0, 0, 1, 0]


def test_request_past_trace_end_is_truncated_at_last_arrival():
    assert concurrency([0.0, 2.5], [10.0, 10.0]).tolist() == [1, 1, 2]


def test_fractional_unix_timestamps_ending_on_a_boundary(tmp_path):
    trace = tmp_path / "trace.csv"
    trace.write_text("t,prompt,out\n1700000000,0,1\n1700000001.2,0,32\n1700000002.1,0,1\n")
    assert load_demand(trace, "t", "prompt", "out").tolist() == [1, 1, 1]


def test_scale_maps_peak_to_capacity_over_headroom():
    assert scale_to_pool([1, 2, 4], gpus=12, headroom=0.2).tolist() == [2.5, 5.0, 10.0]


def test_controller_matches_brute_force_trailing_max():
    rng = np.random.default_rng(0)
    demand = rng.uniform(0, 7, 500)
    for window in (0, 1, 7, 60):
        expected = [
            min(8, int(np.ceil(demand[max(0, t - window) : t + 1].max() * 1.1 - 1e-9)))
            for t in range(len(demand))
        ]
        assert hold_series(demand, capacity=8, margin=0.1, window_s=window) == expected


def test_controller_is_stateful_and_capped():
    controller = HoldController(capacity=4, margin=0.5, window_s=2)
    assert [controller.update(t, d) for t, d in enumerate([1, 3, 0, 0, 0])] == [2, 4, 4, 4, 0]


def test_available_is_trailing_minimum():
    hold = np.array([3, 1, 1, 3, 3, 3])
    assert available(hold, 0).tolist() == hold.tolist()
    assert available(hold, 2).tolist() == [3, 1, 1, 1, 1, 3]


def test_lease_runs_and_productive_seconds():
    hold = np.array([3, 1, 1, 1, 3, 0, 0, 3])
    starts, lengths = lease_runs(hold, 2)
    assert starts.tolist() == [1, 5] and lengths.tolist() == [3, 2]
    assert productive_seconds(hold, capacity=3, overhead_s=1, min_useful_s=1) == (7, 5)
    assert productive_seconds(hold, capacity=3, overhead_s=1, min_useful_s=2) == (4, 2)


def test_summarize_reports_shortfall_only_when_recall_lags():
    demand = np.array([1.0, 1.0, 3.0, 3.0, 1.0, 1.0])
    hold = np.array([1, 1, 3, 3, 1, 1])
    instant = summarize(demand, hold, 4, recall_lag_s=0, overhead_s=0, min_useful_s=1)
    lagged = summarize(demand, hold, 4, recall_lag_s=1, overhead_s=0, min_useful_s=1)
    assert instant["short_time"] == 0.0 and instant["harvest"] == (3 * 4 + 1 * 2) / 24
    assert lagged["short_time"] == 1 / 6 and lagged["shortfall"] == 2 / 10
