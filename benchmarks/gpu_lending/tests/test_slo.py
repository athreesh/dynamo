# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from benchmarks.gpu_lending.load.slo import Request, Slo, attainment, recall_endpoint

SLO = Slo(ttft_s=2.0, tpot_s=0.05, target=0.99)


def endpoint(requests, not_before, covered, needed=30):
    requests = sorted(requests, key=lambda r: r.send_s)
    return recall_endpoint(requests, SLO, "b", not_before, covered, lambda a, b: needed)


def req(send, replica="a", ttft=0.2, tpot=0.02, tokens=101, ok=True, done=True):
    first = send + ttft
    return Request(send, replica, tokens, ok, first, first + (tokens - 1) * tpot, tokens if ok else 0, done)


def test_request_slo_covers_ttft_tpot_completeness_and_failure():
    assert req(0).meets(SLO)
    assert not req(0, ttft=2.5).meets(SLO)
    assert not req(0, tpot=0.06).meets(SLO)
    assert not req(0, ok=False).meets(SLO)
    assert req(0, tokens=1, tpot=9).meets(SLO)  # one token has no inter-token time
    stalled = req(0, tokens=3, tpot=0.1)  # 0.2 s for two tokens: over 50 ms each, within a 0.25 s allowance
    assert not stalled.meets(SLO) and stalled.meets(Slo(2.0, 0.05, 0.99, slack_s=0.25))
    short = req(0)
    short.tokens = 50
    assert not short.meets(SLO)
    assert not Request(0.0, None, 10, done=True).meets(SLO)  # unroutable request is a miss
    assert attainment([req(0), req(1, ttft=3)], SLO) == 0.5 and attainment([], SLO) is None


def test_endpoint_is_the_start_of_the_first_clean_interval():
    pool = [req(t, "a") for t in range(0, 100)]
    back = [req(t + 0.5, "b") for t in range(40, 100)]
    back[0] = req(40.5, "b", ttft=5.0)  # first request to the returned replica is slow
    start, _ = endpoint(pool + back, 30.0, 200.0)
    assert start == 41.5
    dense = busy(40.0, 100.0) + [req(40.1, "b", ttft=5.0)]
    assert endpoint(dense, 30.0, 200.0)[0] == 40.0  # one slow reply in 121 keeps the replica above target


def test_endpoint_waits_for_unfinished_requests_and_for_pool_attainment():
    back = [req(t + 0.5, "b") for t in range(40, 80)]
    pending = [req(t, "a") for t in range(0, 100)]
    pending[60] = req(60, "a", done=False)
    assert endpoint(pending + back, 30.0, 200.0) == (None, 40.5)  # first candidate still open
    degraded = [req(t, "a", ttft=3.0 if t < 60 else 0.2) for t in range(0, 130)]
    back = [req(t + 0.5, "b") for t in range(40, 130)]
    start, _ = endpoint(degraded + back, 30.0, 200.0)
    assert start == 59.5  # first interval that contains no slow pool request
    assert endpoint([req(t, "a") for t in range(50)], 0.0, 200.0) == (None, 170.0)


def busy(start, end, replica="b", **kwargs):
    return [req(start + i / 4, replica, **kwargs) for i in range(int((end - start) * 4))]


def test_interval_is_not_certified_before_it_has_elapsed_under_load():
    load = busy(5.0, 60.0)
    assert endpoint(load, 0.0, 6.0) == (None, 5.0)
    assert endpoint(load, 0.0, 34.9) == (None, 5.0)
    assert endpoint(load, 0.0, 35.0) == (5.0, 5.0)
    load[20] = Request(10.0, "b", 101, True, 10.2, 12.2, 50, True)  # a short reply sent later inside [5, 35)
    assert endpoint(load, 0.0, 100.0)[0] == 10.25


def test_quiet_interval_never_certifies_and_a_loaded_one_does():
    quiet = [req(5.0, "b"), req(20.0, "b")]
    assert endpoint(quiet, 0.0, 500.0) == (None, 470.0)
    # 4 requests per second for 30 s is 120 requests: enough only if the rest could carry fewer.
    loaded = busy(100.0, 140.0)
    assert endpoint(quiet + loaded, 0.0, 500.0, needed=119)[0] == 100.0
    assert endpoint(quiet + loaded, 0.0, 500.0, needed=120)[0] is None


def test_resuming_bounds_the_work_to_the_open_evidence_span():
    history = [req(t / 10, "a") for t in range(100_000)]  # 10,000 s of load that never needed "b"
    start, resume = endpoint(history + [req(9000.05, "b")], 9000.0, 9500.0, needed=10_000)
    assert start is None and resume == 9470.0  # everything before it is rejected for good
    tail = [r for r in history if r.send_s >= resume]
    assert len(tail) == 5300 and endpoint(tail, resume, 9500.0, needed=10_000) == (None, 9470.0)
