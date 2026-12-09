# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replica lifecycle and the tick loop that drives ``stepping.step``.

Model (stated so it can be challenged):

* One worker component with two generations, ``old`` and ``new``.
* A replica is ``pending`` (declared, no GPU), ``starting`` (holds GPUs and
  becomes ready ``startup_s`` after it is scheduled), ``ready`` (serves), or
  ``terminating`` (has stopped serving but holds GPUs for ``terminate_s``).
* ``gpu_cap`` caps the replicas that hold GPUs. A pending replica is scheduled
  FIFO when a slot is free, which is how a cluster with no spare GPUs behaves
  under ``maxSurge > 0``.
* A scale-down removes pending replicas first, then starting ones (newest
  first), then ready ones, as the ReplicaSet controller does.
* The operator reconciles once per tick. The real operator reconciles on DCD
  status events, so a tick of a few seconds approximates it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from .stepping import ComponentState, rollout_complete, step

PENDING, STARTING, READY, TERMINATING = "pending", "starting", "ready", "terminating"


@dataclass
class Replica:
    gen: str
    state: str
    created: float
    ready_at: Optional[float] = None
    gone_at: Optional[float] = None


@dataclass(frozen=True)
class FleetConfig:
    startup_s: float
    gpu_cap: Optional[int] = None
    gpus_per_replica: int = 1
    terminate_s: float = 0.0
    tick_s: float = 10.0


class Fleet:
    def __init__(self, cfg: FleetConfig):
        self.cfg = cfg
        self.replicas: list[Replica] = []

    @classmethod
    def steady(cls, cfg: FleetConfig, gen: str, n: int, now: float = 0.0) -> "Fleet":
        fleet = cls(cfg)
        fleet.replicas = [Replica(gen, READY, now, ready_at=now) for _ in range(n)]
        return fleet

    def _live(self, gen: str) -> list[Replica]:
        return [r for r in self.replicas if r.gen == gen and r.state != TERMINATING]

    def holding_gpus(self) -> int:
        return sum(
            1 for r in self.replicas if r.state in (STARTING, READY, TERMINATING)
        )

    def state(self, gen: str) -> ComponentState:
        live = self._live(gen)
        return ComponentState(
            spec=len(live), available=sum(1 for r in live if r.state == READY)
        )

    def ready(self, gen: Optional[str] = None) -> int:
        return sum(
            1
            for r in self.replicas
            if r.state == READY and (gen is None or r.gen == gen)
        )

    def starting(self, gen: str) -> int:
        return sum(1 for r in self.replicas if r.gen == gen and r.state == STARTING)

    def scale(self, gen: str, target: int, now: float) -> None:
        live = self._live(gen)
        if len(live) < target:
            self.replicas.extend(
                Replica(gen, PENDING, now) for _ in range(target - len(live))
            )
            return
        excess = len(live) - target
        order = {PENDING: 0, STARTING: 1, READY: 2}
        # Pending first, then starting (newest first), then ready (newest first).
        for r in sorted(live, key=lambda r: (order[r.state], -r.created))[:excess]:
            if r.state == PENDING:
                self.replicas.remove(r)
            else:
                r.state = TERMINATING
                r.gone_at = now + self.cfg.terminate_s

    def advance(self, now: float) -> None:
        """Finish terminations, promote ready replicas, then schedule pending FIFO."""
        self.replicas = [
            r
            for r in self.replicas
            if not (
                r.state == TERMINATING and r.gone_at is not None and r.gone_at <= now
            )
        ]
        for r in self.replicas:
            if r.state == STARTING and r.ready_at is not None and r.ready_at <= now:
                r.state = READY
        cap = self.cfg.gpu_cap
        for r in sorted(
            (r for r in self.replicas if r.state == PENDING), key=lambda r: r.created
        ):
            if cap is not None and self.holding_gpus() >= cap:
                break
            r.state = STARTING
            r.ready_at = now + self.cfg.startup_s


@dataclass
class Sample:
    t: float
    desired: int
    old_spec: int
    new_spec: int
    old_ready: int
    new_ready: int
    gpus: int
    min_available: int
    static_min_available: int
    floor_limited: bool
    targets_changed: bool
    new_starting: int = 0


@dataclass
class RolloutRun:
    start: float
    samples: list[Sample] = field(default_factory=list)
    # First tick at which new ready >= desired and old ready == 0.
    serving_complete_at: Optional[float] = None
    # First tick at which, in addition, no old replica holds GPUs (drained).
    completed_at: Optional[float] = None


def run_rollout(
    fleet: Fleet,
    start: float,
    end: float,
    desired_fn: Callable[[float], int],
    max_surge: str | int | None = None,
    max_unavailable: str | int | None = None,
    min_serving_fn: Optional[Callable[[float], Optional[int]]] = None,
    floor_cap: str = "spec",
) -> RolloutRun:
    """Step a rollout from ``old`` to ``new`` until completion or ``end``.

    ``desired_fn`` is the DGD's replica count over time (Planner may change it
    mid-rollout). ``min_serving_fn`` returns the published floor, or ``None``
    when no valid decision exists, so the static floor applies.
    """
    run = RolloutRun(start=start)
    prev: Optional[tuple[int, int]] = None
    t = start
    while t <= end:
        fleet.advance(t)
        desired = desired_fn(t)
        old, new = fleet.state("old"), fleet.state("new")
        # completeRollingUpdate (reconciler ~L708-760) waits for old workloads
        # to drain and be deleted before it records completion, so terminating
        # old replicas keep holding GPUs until then.
        if rollout_complete(desired, fleet.ready("old"), fleet.ready("new")):
            if run.serving_complete_at is None:
                run.serving_complete_at = t
            if not any(r.gen == "old" for r in fleet.replicas):
                run.completed_at = t
                break
        min_serving = min_serving_fn(t) if min_serving_fn else None
        res = step(
            desired, old, new, max_surge, max_unavailable, min_serving, floor_cap
        )
        fleet.scale("old", res.old_target, t)
        fleet.scale("new", res.new_target, t)
        fleet.advance(t)
        targets = (res.old_target, res.new_target)
        run.samples.append(
            Sample(
                t=t,
                desired=desired,
                old_spec=res.old_target,
                new_spec=res.new_target,
                old_ready=fleet.ready("old"),
                new_ready=fleet.ready("new"),
                gpus=fleet.holding_gpus() * fleet.cfg.gpus_per_replica,
                min_available=res.min_available,
                static_min_available=res.static_min_available,
                floor_limited=res.floor_limited,
                targets_changed=targets != prev,
                new_starting=fleet.starting("new"),
            )
        )
        prev = targets
        t += fleet.cfg.tick_s
    return run
