# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from benchmarks.gpu_lending.load.slo import Request, Slo, attainment, recall_endpoint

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
    start, why = recall_endpoint(pool + back, SLO, "b", not_before_s=30.0, covered_s=200.0, min_requests=lambda a, b: 30)
    assert (start, why) == (41.5, None)


def test_endpoint_waits_for_unfinished_requests_and_for_pool_attainment():
    back = [req(t + 0.5, "b") for t in range(40, 80)]
    pending = [req(t, "a") for t in range(0, 100)]
    pending[60] = req(60, "a", done=False)
    assert recall_endpoint(pending + back, SLO, "b", 30.0, 200.0, lambda a, b: 30) == (None, "pending")
    degraded = [req(t, "a", ttft=3.0 if t < 60 else 0.2) for t in range(0, 130)]
    back = [req(t + 0.5, "b") for t in range(40, 130)]
    start, _ = recall_endpoint(degraded + back, SLO, "b", 30.0, 200.0, lambda a, b: 30)
    assert start == 59.5  # first interval that contains no slow pool request
    assert recall_endpoint([req(t, "a") for t in range(50)], SLO, "b", 0.0, 200.0, lambda a, b: 30) == (None, "none")


def busy(start, end, replica="b", **kwargs):
    return [req(start + i / 4, replica, **kwargs) for i in range(int((end - start) * 4))]


def test_interval_is_not_certified_before_it_has_elapsed_under_load():
    load = busy(5.0, 60.0)
    assert recall_endpoint(load, SLO, "b", 0.0, covered_s=6.0, min_requests=lambda a, b: 30) == (None, "pending")
    assert recall_endpoint(load, SLO, "b", 0.0, covered_s=34.9, min_requests=lambda a, b: 30) == (None, "pending")
    assert recall_endpoint(load, SLO, "b", 0.0, covered_s=35.0, min_requests=lambda a, b: 30) == (5.0, None)
    load[20] = req(10.0, "b", ttft=9.0)  # a miss sent later inside [5, 35)
    start, _ = recall_endpoint(load, SLO, "b", 0.0, covered_s=100.0, min_requests=lambda a, b: 30)
    assert start == 10.25


def test_quiet_interval_never_certifies_and_a_loaded_one_does():
    quiet = [req(5.0, "b"), req(20.0, "b")]
    assert recall_endpoint(quiet, SLO, "b", 0.0, covered_s=500.0, min_requests=lambda a, b: 30) == (None, "none")
    # 4 requests per second for 30 s is 120 requests: enough only if the rest could carry fewer.
    loaded = busy(100.0, 140.0)
    assert recall_endpoint(quiet + loaded, SLO, "b", 0.0, 500.0, min_requests=lambda a, b: 119) == (100.0, None)
    assert recall_endpoint(quiet + loaded, SLO, "b", 0.0, 500.0, min_requests=lambda a, b: 120) == (None, "none")
