# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
import time

import pytest

from benchmarks.gpu_lending.cycle.machine import StepTimeout
from benchmarks.gpu_lending.load.gateway import Gateway
from benchmarks.gpu_lending.load.slo import Slo

SLO = Slo(ttft_s=0.5, tpot_s=0.05, target=0.99)


def sender(service_s=0.02, fail_ip=None, seen=None):
    async def send(ip, request, context_tokens):
        if seen is not None:
            seen.append((ip, context_tokens))
        if ip == fail_ip:
            raise RuntimeError("connection refused")
        await asyncio.sleep(service_s)
        request.first_s = request.last_s = time.monotonic()
        request.tokens, request.ok = request.tokens_wanted, True

    return send


def test_requests_spread_by_load_and_failures_are_misses():
    seen = []
    gateway = Gateway(SLO, sender(fail_ip="10.0.0.2", seen=seen), capacity_rps=1.0, probe=None, poll_s=0.01)
    gateway.add("a", "10.0.0.1")
    gateway.add("b", "10.0.0.2")
    asyncio.run(gateway.run([(i * 0.001, 50, 1) for i in range(40)]))
    by_replica = {n: [r for r in gateway.requests if r.replica == n] for n in "ab"}
    assert len(by_replica["a"]) > 0 and len(by_replica["b"]) > 0 and seen[0][1] == 50
    assert all(r.meets(SLO) for r in by_replica["a"]) and not any(r.ok for r in by_replica["b"])
    assert all(r.done for r in gateway.requests) and gateway.in_flight == {"a": 0, "b": 0}


def test_no_routable_replica_is_a_miss_and_removed_replica_gets_nothing():
    gateway = Gateway(SLO, sender(), capacity_rps=1.0, probe=None)
    asyncio.run(gateway.run([(0.0, 10, 1)]))
    assert gateway.requests[0].replica is None and not gateway.requests[0].meets(SLO)
    gateway.add("a", "10.0.0.1")
    gateway.add("b", "10.0.0.2")
    gateway.remove("b")
    asyncio.run(gateway.run([(i * 0.001, 10, 1) for i in range(10)]))
    assert {r.replica for r in gateway.requests[1:]} == {"a"}


def test_back_end_calls_work_from_another_thread_while_load_runs():
    gateway = Gateway(SLO, sender(service_s=0.05), capacity_rps=1.0, probe=None, poll_s=0.01)
    gateway.add("a", "10.0.0.1")
    result = {}

    def lend_and_recall():
        time.sleep(0.1)
        gateway.remove("a")
        gateway.wait_drained("a", time.monotonic() + 2)
        result["drained_in_flight"] = gateway.in_flight["a"]
        gateway.add("b", "10.0.0.2")
        try:
            gateway.recall_endpoint("b", time.monotonic() + 0.3)
        except StepTimeout as error:
            result["timeout"] = str(error)

    thread = threading.Thread(target=lend_and_recall)
    thread.start()
    asyncio.run(gateway.run([(i * 0.01, 10, 1) for i in range(60)]))
    thread.join()
    assert result["drained_in_flight"] == 0
    # A 30 s interval cannot be verified within 0.3 s, so the endpoint wait must time out.
    assert "no qualifying interval" in result["timeout"]
    assert {r.replica for r in gateway.requests} >= {"a", "b"}


def test_wait_drained_times_out_when_requests_never_finish():
    gateway = Gateway(SLO, sender(), capacity_rps=1.0, probe=None, poll_s=0.01)
    gateway.add("a", "10.0.0.1")
    gateway.in_flight["a"] = 1
    with pytest.raises(StepTimeout):
        gateway.wait_drained("a", time.monotonic() + 0.05)


def test_probe_gets_the_time_left_and_refuses_a_passed_deadline():
    given = []
    gateway = Gateway(SLO, sender(), capacity_rps=1.0, probe=lambda ip, timeout_s: given.append((ip, timeout_s)))
    gateway.first_token("10.0.0.1", time.monotonic() + 5)
    assert given[0][0] == "10.0.0.1" and 4 < given[0][1] <= 5
    with pytest.raises(StepTimeout):
        gateway.first_token("10.0.0.1", time.monotonic() - 1)


def test_endpoint_needs_load_that_covers_the_interval_and_needs_the_replica():
    gateway = Gateway(SLO, sender(service_s=0.0), capacity_rps=1.0, probe=None, poll_s=0.01)
    gateway.add("a", "10.0.0.1")
    gateway.add("b", "10.0.0.2")
    asyncio.run(gateway.run([(i * 0.001, 10, 1) for i in range(40)]))
    first_b = min(r.send_s for r in gateway.requests if r.replica == "b")
    # The schedule ended at once, so no 30 s interval was ever under load.
    with pytest.raises(StepTimeout):
        gateway.recall_endpoint("b", time.monotonic() + 0.05)
    gateway.ended_s = first_b + 30.0
    # One other replica at 1 request/s carries 30 requests in 30 s; 40 arrived, so "b" was needed.
    assert gateway.recall_endpoint("b", time.monotonic() + 0.05) == int(first_b * 1e9)
    # A replica leaving after the interval must not change the verdict for it.
    gateway.capacity_rps = 1.5  # the other replica could have carried 45, more than the 40 sent
    gateway.sizes.append((first_b + 31.0, 1))
    gateway.replicas.pop("a")
    with pytest.raises(StepTimeout):
        gateway.recall_endpoint("b", time.monotonic() + 0.05)
    assert gateway.servable_without_one(first_b, first_b + 30.0) == 45.0
    assert gateway.servable_without_one(first_b + 31.0, first_b + 61.0) == 0.0


def test_a_poll_cannot_see_coverage_newer_than_its_requests():
    gateway = Gateway(SLO, sender(), capacity_rps=1.0, probe=None)
    gateway.add("a", "10.0.0.1")
    with gateway.lock:  # a poll holds the lock while it reads requests and the coverage time
        admitted = threading.Thread(target=gateway._admit, args=(1,))
        admitted.start()
        admitted.join(timeout=0.1)
        assert admitted.is_alive() and gateway.requests == []  # the arrival waits unstamped
        covered_s = time.monotonic()
    admitted.join()
    assert gateway.requests[0].send_s >= covered_s  # it falls after the poll's coverage
