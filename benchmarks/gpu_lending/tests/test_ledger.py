# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from benchmarks.gpu_lending.cycle.machine import StepTimeout
from benchmarks.gpu_lending.k8s import pods
from benchmarks.gpu_lending.k8s.ledger import LedgerDir, parse


def line(event, second, **fields):
    return json.dumps({"event": event, "wall_ns": int(second * 1e9), "monotonic_ns": 0, **fields})


LEDGER = [
    line("process_start", 0),
    line("engine_ready", 60),
    line("first_token", 61),
    line("progress", 62, completed_tokens=0, in_flight_tokens=900),
    line("trajectory", 100, number=1, turns=4, tokens=2000, in_flight_tokens=700),
    line("trajectory", 140, number=2, turns=6, tokens=3000, in_flight_tokens=400),
    line("progress", 150, completed_tokens=5000, in_flight_tokens=1234),
    '{"event": "trajectory", "wall_ns": 151',
]


def test_only_finished_trajectories_count_and_the_rest_is_lost():
    lease = parse(LEDGER)
    assert (lease.work.trajectories_completed, lease.work.tokens_completed, lease.work.tokens_lost) == (2, 5000, 1234)
    assert lease.productive_seconds == pytest.approx(140 - 61)
    assert lease.engine_ready_ns == 60e9 and lease.last_record_ns == 150e9


def test_lease_with_no_finished_trajectory_is_unproductive():
    lease = parse(LEDGER[:4])
    assert lease.work.tokens_completed == 0 and lease.work.tokens_lost == 900 and lease.productive_seconds == 0.0
    assert parse([]).productive_seconds == 0.0


def test_completion_after_a_heartbeat_is_not_also_counted_as_lost():
    ledger = [
        line("first_token", 1),
        line("progress", 2, completed_tokens=0, in_flight_tokens=900),
        line("trajectory", 2.5, number=1, turns=4, tokens=1000, in_flight_tokens=0),
    ]
    work = parse(ledger).work
    assert (work.tokens_completed, work.tokens_lost) == (1000, 0)


class Clock:
    now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_ledger_dir_reads_by_pod_name_and_times_out_without_a_token(tmp_path):
    ledgers = LedgerDir(tmp_path, clock=Clock())
    assert ledgers.work("slot0-borrow-1").tokens_completed == 0
    ledgers.path("slot0-borrow-1").write_text("\n".join(LEDGER[:2]))
    with pytest.raises(StepTimeout):
        ledgers.first_token("slot0-borrow-1", deadline=5.0)
    ledgers.first_token("slot0-borrow-1", deadline=5.0, stop=lambda: True)  # a recall ends the wait without a token
    ledgers.path("slot0-borrow-1").write_text("\n".join(LEDGER))
    ledgers.first_token("slot0-borrow-1", deadline=5.0)
    assert ledgers.work("slot0-borrow-1").trajectories_completed == 2


def test_borrower_pod_runs_the_rollout_script_with_its_ledger():
    pod = pods.serving_pod(
        "slot0-borrow-1", "ns", role="borrower", model_path="/hf-cache/m", script="rollout_app.py",
        env_extra={"LEDGER_DIR": "/hf-cache/ledger", "ROLLOUT_CONCURRENCY": 32},
    )  # fmt: skip
    container = pod["spec"]["containers"][0]
    assert container["command"] == ["python3", "/snapshot-app/rollout_app.py"]
    env = {e["name"]: e["value"] for e in container["env"]}
    assert env["LEDGER_DIR"] == "/hf-cache/ledger" and env["ROLLOUT_CONCURRENCY"] == "32"


def test_a_reused_slot_reads_only_its_own_lease(tmp_path):
    ledgers = LedgerDir(tmp_path, clock=Clock())
    ledgers.path("slot0-aaaaaa-borrow-1").write_text("\n".join(LEDGER))  # an earlier run's ledger
    assert ledgers.work("slot0-bbbbbb-borrow-1").tokens_completed == 0
    with pytest.raises(StepTimeout):
        ledgers.first_token("slot0-bbbbbb-borrow-1", deadline=1.0)
