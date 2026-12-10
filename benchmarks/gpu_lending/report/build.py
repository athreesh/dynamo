# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builds the readout from raw run files: cycle records, request records, ledgers.

Every number in the report is recomputed here from the raw files, so a
reviewer can rerun this on the same directory and compare.
"""

import argparse
import json
import statistics
from pathlib import Path

from ..cycle import schema as s
from ..k8s.ledger import LedgerDir
from ..load.slo import Request, Slo, attainment
from . import tests_of_record as t


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def load_cycles(directory):
    """(natural cycles, injected-fault cycles), each a list of (CycleResult, record)."""
    records = [r for r in read_jsonl(Path(directory) / "cycles.jsonl") if "cycle" in r]
    pairs = [(s.CycleResult.from_json(json.dumps(r["cycle"])), r) for r in records]
    return [p for p in pairs if not p[1].get("injected")], [p for p in pairs if p[1].get("injected")]


def window_attainment(directory, slo):
    requests = [Request(**r) for r in read_jsonl(Path(directory) / "requests.jsonl")]
    return attainment(requests, slo), len(requests)


def leases(cycles, ledgers):
    """The ledger of every borrower pod named in the cycles' identities."""
    names = [k for c, _ in cycles for k in c.identity if "-borrow-" in k and not k.endswith("_ns")]
    return [ledgers.lease(name) for name in names]


def quantiles(values):
    values = sorted(values)
    if not values:
        return None
    pick = lambda p: values[min(len(values) - 1, int(p * len(values)))]  # noqa: E731
    return {"n": len(values), "median": statistics.median(values), "p95": pick(0.95), "p99": pick(0.99), "max": values[-1]}


def phase_table(cycles):
    """Seconds spent reaching each recall phase, over cycles that reached it."""
    spent = {}
    for cycle, _ in cycles:
        for phase, seconds in cycle.phase_budget().items():
            spent.setdefault(phase, []).append(seconds)
    table = {phase: quantiles(spent[phase]) for phase in s.PHASES if phase in spent}
    table["trigger_to_endpoint"] = quantiles([c.recall_seconds for c, _ in cycles if c.recall_seconds is not None])
    return table


def summarize(cohort_dir, pairs, ledger_dir, slo, reserved_gpus, window_s):
    """pairs: (lending_dir, control_dir) per window pair. Returns the readout as a dict."""
    ledgers = LedgerDir(ledger_dir)
    used = [str(Path(directory).resolve()) for pair in pairs for directory in pair]
    if len(set(used)) != len(used):
        raise ValueError("a window directory is listed more than once")
    natural, injected = load_cycles(cohort_dir)
    cohort = [c for c, _ in natural]
    control, treatment, productive, windows = [], [], 0.0, []
    for lending_dir, control_dir in pairs:
        if not all((Path(arm) / "complete").exists() for arm in (lending_dir, control_dir)):
            continue  # an arm that failed or was cut short is not an observation
        on, on_n = window_attainment(lending_dir, slo)
        off, off_n = window_attainment(control_dir, slo)
        seconds = sum(lease.productive_seconds for lease in leases(load_cycles(lending_dir)[0], ledgers))
        control.append(off)
        treatment.append(on)
        productive += seconds
        windows.append({"lending": on, "control": off, "requests": [on_n, off_n], "productive_gpu_s": seconds})
    work = [lease.work for lease in leases(natural, ledgers)]
    tests = {
        "recall_within_60s": t.recall_within(cohort),
        "failure_rate": t.failure_rate(cohort),
        "attainment_loss": t.attainment_loss(control, treatment) if windows else {"verdict": t.INCONCLUSIVE, "pairs": 0},
        "harvest": t.harvest(productive, reserved_gpus * window_s * len(windows)) if len(windows) >= 5
        else {"verdict": t.INCONCLUSIVE, "pairs": len(windows)},  # no window verdict before five finished pairs
    }
    return {
        "verdict": t.overall([test["verdict"] for test in tests.values()]),
        "tests": tests,
        "recall_phases_s": phase_table(natural),
        "injected": [{"cycle_id": c.cycle_id, "fault": r["injected"], "outcome": c.outcome} for c, r in injected],
        "cohort_work": {
            "leases": len(work),
            "trajectories": sum(w.trajectories_completed for w in work),
            "tokens_completed": sum(w.tokens_completed for w in work),
            "tokens_lost": sum(w.tokens_lost for w in work),
        },
        "windows": windows,
    }


def render(readout):
    lines = [f"# GPU lending POC readout: {readout['verdict']}", "", "| Test | Verdict | Detail |", "|---|---|---|"]
    for name, test in readout["tests"].items():
        detail = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in test.items() if k != "verdict")
        lines.append(f"| {name} | {test['verdict']} | {detail} |")
    lines += ["", "## Recall phases (seconds)", "", "| Phase | n | median | p95 | p99 | max |", "|---|---|---|---|---|---|"]
    for phase, q in readout["recall_phases_s"].items():
        if q:
            lines.append(f"| {phase} | {q['n']} | {q['median']:.2f} | {q['p95']:.2f} | {q['p99']:.2f} | {q['max']:.2f} |")
    work = readout["cohort_work"]
    lines += ["", "## Borrower work in the cohort", "", f"{work['leases']} leases finished {work['trajectories']} "
              f"trajectories ({work['tokens_completed']} tokens); {work['tokens_lost']} tokens were in trajectories "
              "cut off by a recall and are lost.", "", f"Injected-fault cycles, reported separately: {readout['injected']}"]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", required=True)
    p.add_argument("--pair", action="append", default=[], help="LENDING_DIR,CONTROL_DIR; repeat per window pair")
    p.add_argument("--ledgers", required=True)
    p.add_argument("--slo", required=True, help='JSON, e.g. {"ttft_s": 2, "tpot_s": 0.05, "target": 0.99, "slack_s": 0.25}')
    p.add_argument("--reserved-gpus", type=int, default=8)
    p.add_argument("--window-s", type=float, default=4 * 3600.0)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    readout = summarize(a.cohort, [pair.split(",") for pair in a.pair], a.ledgers, Slo(**json.loads(a.slo)),
                        a.reserved_gpus, a.window_s)  # fmt: skip
    print(json.dumps(readout, indent=1, default=str) if a.json else render(readout))


if __name__ == "__main__":
    main()
