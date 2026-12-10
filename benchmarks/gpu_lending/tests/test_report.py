# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import asdict

import pytest

from benchmarks.gpu_lending.cycle import schema as s
from benchmarks.gpu_lending.load.slo import Request, Slo
from benchmarks.gpu_lending.report import build

SLO = Slo(ttft_s=2.0, tpot_s=0.05, target=0.99)


def cycle_record(number, recall_s=30.0, outcome=s.OK, injected=None):
    cycle = s.CycleResult(f"c{number:04d}", "snapshot_restore", outcome=outcome)
    marks = [(s.RECALL_TRIGGER, 0.0), (s.BORROWER_STOPPED, 0.5), (s.DEVICE_RELEASED, 5.0)]
    if outcome == s.OK:
        marks += [(s.SERVING_STARTED, 6.0), (s.ENGINE_READY, 28.0), (s.FIRST_TOKEN, 29.0), (s.RECALL_ENDPOINT, recall_s)]
    cycle.marks = [s.Mark(phase, 0, int(at * 1e9)) for phase, at in marks]
    cycle.identity = {f"slot0-ab12cd-borrow-{number}": "uid", "borrower_nvml_released_ns": "5"}
    return {"cycle": asdict(cycle), "slot": "slot0-ab12cd", "injected": injected}


def write(directory, cycles=(), requests=()):
    directory.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(c) for c in cycles] + [json.dumps({"recovery": {"acted": False}})]
    (directory / "cycles.jsonl").write_text("\n".join(lines) + "\n")
    (directory / "requests.jsonl").write_text("".join(json.dumps(asdict(r)) + "\n" for r in requests))
    (directory / "complete").touch()


def requests(count, misses):
    good = Request(0.0, "a", 11, True, 0.1, 0.3, 11, True)
    slow = Request(0.0, "a", 11, True, 5.0, 5.2, 11, True)
    return [slow] * misses + [good] * (count - misses)


def ledger(directory, name, tokens):
    directory.mkdir(exist_ok=True)
    events = [("first_token", 10, {}), ("trajectory", 110, {"tokens": tokens, "in_flight_tokens": 40})]
    lines = [json.dumps({"event": e, "wall_ns": int(at * 1e9), "monotonic_ns": 0, **extra}) for e, at, extra in events]
    (directory / f"{name}.jsonl").write_text("\n".join(lines) + "\n")


def test_readout_is_recomputed_from_raw_files(tmp_path):
    cohort = [cycle_record(n) for n in range(299)] + [cycle_record(900, outcome=s.TIMEOUT, injected="kill_restore")]
    write(tmp_path / "cohort", cohort)
    pairs = []
    for n in range(5):
        write(tmp_path / f"on{n}", [cycle_record(1000 + n)], requests(1000, misses=7))
        write(tmp_path / f"off{n}", [], requests(1000, misses=5))
        ledger(tmp_path / "ledgers", f"slot0-ab12cd-borrow-{1000 + n}", tokens=5000)
        pairs.append((tmp_path / f"on{n}", tmp_path / f"off{n}"))
    ledger(tmp_path / "ledgers", "slot0-ab12cd-borrow-0", tokens=2000)
    readout = build.summarize(tmp_path / "cohort", pairs, tmp_path / "ledgers", SLO, reserved_gpus=8, window_s=40.0)
    tests = readout["tests"]
    assert tests["recall_within_60s"]["triggered"] == 299 and tests["recall_within_60s"]["verdict"] == "pass"
    assert tests["failure_rate"]["failures"] == 0 and tests["failure_rate"]["verdict"] == "pass"
    assert tests["attainment_loss"]["mean_loss"] == pytest.approx(0.002) and tests["attainment_loss"]["verdict"] == "pass"
    # Five leases of 100 productive seconds over 5 windows x 8 GPUs x 40 s = 1600 GPU-seconds.
    assert tests["harvest"]["ratio"] == 500 / 1600 and readout["verdict"] == "go"
    assert readout["injected"] == [{"cycle_id": "c0900", "fault": "kill_restore", "outcome": s.TIMEOUT}]
    assert readout["recall_phases_s"]["engine_ready"]["median"] == 22.0
    assert readout["recall_phases_s"]["trigger_to_endpoint"] == {"n": 299, "median": 30.0, "p95": 30.0, "p99": 30.0, "max": 30.0}
    assert readout["cohort_work"] == {"leases": 299, "trajectories": 1, "tokens_completed": 2000, "tokens_lost": 40}
    text = build.render(readout)
    assert text.startswith("# GPU lending POC readout: go") and "| failure_rate | pass |" in text
    with pytest.raises(ValueError, match="more than once"):  # a repeated pair is not five observations
        build.summarize(tmp_path / "cohort", pairs[:1] * 5, tmp_path / "ledgers", SLO, reserved_gpus=8, window_s=40.0)
    one = build.summarize(tmp_path / "cohort", pairs[:1], tmp_path / "ledgers", SLO, reserved_gpus=8, window_s=400.0)
    assert one["tests"]["harvest"] == {"verdict": "inconclusive", "pairs": 1} and one["verdict"] == "inconclusive"
    (pairs[4][1] / "complete").unlink()  # the fifth control arm did not finish
    four = build.summarize(tmp_path / "cohort", pairs, tmp_path / "ledgers", SLO, reserved_gpus=8, window_s=40.0)
    assert four["tests"]["harvest"]["pairs"] == 4 and len(four["windows"]) == 4 and four["verdict"] == "inconclusive"


def test_missing_windows_leave_the_readout_inconclusive(tmp_path):
    write(tmp_path / "cohort", [cycle_record(n) for n in range(299)])
    readout = build.summarize(tmp_path / "cohort", [], tmp_path / "ledgers", SLO, reserved_gpus=8, window_s=40.0)
    assert readout["tests"]["harvest"]["verdict"] == "inconclusive" and readout["verdict"] == "inconclusive"
