# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Result record for one lend/borrow/recall cycle."""

import json
from dataclasses import asdict, dataclass, field

# Phase marks in the order a clean cycle produces them. Recall time runs from
# RECALL_TRIGGER to RECALL_ENDPOINT.
LEND_TRIGGER = "lend_trigger"
SERVING_DRAINED = "serving_drained"
SERVING_RELEASED = "serving_released"
BORROWER_STARTED = "borrower_started"
BORROWER_FIRST_TOKEN = "borrower_first_token"
RECALL_TRIGGER = "recall_trigger"
BORROWER_STOPPED = "borrower_stopped"
DEVICE_RELEASED = "device_released"
SERVING_STARTED = "serving_started"
ENGINE_READY = "engine_ready"
FIRST_TOKEN = "first_token"
RECALL_ENDPOINT = "recall_endpoint"

PHASES = (
    LEND_TRIGGER,
    SERVING_DRAINED,
    SERVING_RELEASED,
    BORROWER_STARTED,
    BORROWER_FIRST_TOKEN,
    RECALL_TRIGGER,
    BORROWER_STOPPED,
    DEVICE_RELEASED,
    SERVING_STARTED,
    ENGINE_READY,
    FIRST_TOKEN,
    RECALL_ENDPOINT,
)

OK, FAILED, TIMEOUT = "ok", "failed", "timeout"


@dataclass
class Mark:
    phase: str
    wall_ns: int
    monotonic_ns: int


@dataclass
class BorrowerWork:
    trajectories_completed: int = 0
    tokens_completed: int = 0
    tokens_lost: int = 0


@dataclass
class CycleResult:
    cycle_id: str
    mechanism: str
    outcome: str = OK
    failed_phase: str | None = None
    error: str | None = None
    marks: list[Mark] = field(default_factory=list)
    work: BorrowerWork = field(default_factory=BorrowerWork)
    identity: dict[str, str] = field(default_factory=dict)  # gpu_uuid, pod UIDs
    cleanup_error: str | None = None
    work_error: str | None = None  # the borrower's ledger could not be read

    def at(self, phase):
        for mark in self.marks:
            if mark.phase == phase:
                return mark.monotonic_ns
        return None

    def seconds(self, start_phase, end_phase):
        start, end = self.at(start_phase), self.at(end_phase)
        if start is None or end is None:
            return None
        return (end - start) / 1e9

    @property
    def recall_seconds(self):
        """None unless the cycle reached the recall endpoint."""
        return self.seconds(RECALL_TRIGGER, RECALL_ENDPOINT)

    def phase_budget(self):
        """Seconds spent reaching each recall phase from the previous mark."""
        recall = [m for m in self.marks if PHASES.index(m.phase) >= PHASES.index(RECALL_TRIGGER)]
        return {b.phase: (b.monotonic_ns - a.monotonic_ns) / 1e9 for a, b in zip(recall, recall[1:])}

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text):
        raw = json.loads(text)
        raw["marks"] = [Mark(**m) for m in raw["marks"]]
        raw["work"] = BorrowerWork(**raw["work"])
        return cls(**raw)
