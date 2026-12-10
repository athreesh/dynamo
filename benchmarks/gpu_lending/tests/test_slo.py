# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from benchmarks.gpu_lending.load.slo import Request, Slo, attainment, paired_loss_bound, recall_endpoint

SLO = Slo(ttft_s=2.0, tpot_s=0.05, target=0.99)


def req(send, replica="a", ttft=0.2, tpot=0.02, tokens=101, ok=True, done=True):
    first = send + ttft
    return Request(send, replica, tokens, ok, first, first + (tokens - 1) * tpot, tokens if ok else 0, done)


def test_request_slo_covers_ttft_tpot_completeness_and_failure():
    assert req(0).meets(SLO)
    assert not req(0, ttft=2.5).meets(SLO)
    assert not req(0, tpot=0.06).meets(SLO)
    assert not req(0, ok=False).meets(SLO)
    assert req(0, tokens=1, tpot=9).meets(SLO)  # one token has no inter-token time
    short = req(0)
    short.tokens = 50
    assert not short.meets(SLO)
    assert not Request(0.0, None, 10, done=True).meets(SLO)  # unroutable request is a miss
    assert attainment([req(0), req(1, ttft=3)], SLO) == 0.5 and attainment([], SLO) is None


def test_endpoint_is_the_start_of_the_first_clean_interval():
    pool = [req(t, "a") for t in range(0, 100)]
    back = [req(t + 0.5, "b") for t in range(40, 100)]
    back[0] = req(40.5, "b", ttft=5.0)  # first request to the returned replica is slow
    start, why = recall_endpoint(pool + back, SLO, "b", not_before_s=30.0, covered_s=200.0)
    assert (start, why) == (41.5, None)


def test_endpoint_waits_for_unfinished_requests_and_for_pool_attainment():
    back = [req(t + 0.5, "b") for t in range(40, 80)]
    pending = [req(t, "a") for t in range(0, 100)]
    pending[60] = req(60, "a", done=False)
    assert recall_endpoint(pending + back, SLO, "b", 30.0, 200.0) == (None, "pending")
    degraded = [req(t, "a", ttft=3.0 if t < 60 else 0.2) for t in range(0, 130)]
    back = [req(t + 0.5, "b") for t in range(40, 130)]
    start, _ = recall_endpoint(degraded + back, SLO, "b", 30.0, 200.0)
    assert start == 59.5  # first interval that contains no slow pool request
    assert recall_endpoint([req(t, "a") for t in range(50)], SLO, "b", 0.0, 200.0) == (None, "none")


def test_interval_is_not_certified_before_it_has_elapsed_under_load():
    first = [req(5.0, "b")]
    assert recall_endpoint(first, SLO, "b", 0.0, covered_s=6.0) == (None, "pending")
    assert recall_endpoint(first, SLO, "b", 0.0, covered_s=34.9) == (None, "pending")
    later_miss = first + [req(10.0, "b", ttft=9.0), req(20.0, "b")]
    assert recall_endpoint(later_miss, SLO, "b", 0.0, covered_s=36.0) == (None, "pending")  # [20, 50) not covered
    assert recall_endpoint(later_miss, SLO, "b", 0.0, covered_s=50.0) == (20.0, None)
    assert recall_endpoint(first, SLO, "b", 0.0, covered_s=35.0) == (5.0, None)


def test_paired_bound_matches_a_hand_calculation():
    control = [0.995, 0.994, 0.996, 0.995, 0.993]
    treatment = [0.993, 0.993, 0.995, 0.992, 0.992]
    mean, upper = paired_loss_bound(control, treatment)
    assert mean == pytest.approx(0.0016)
    # sd of losses 0.000894, t(0.95, 4) = 2.1318 -> 0.0016 + 2.1318 * 0.000894 / sqrt(5)
    assert upper == pytest.approx(0.0016 + 2.1318 * 0.00089443 / math.sqrt(5), abs=2e-6)
    assert paired_loss_bound([0.99], [0.98])[1] == math.inf
