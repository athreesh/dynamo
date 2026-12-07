# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report replicas the Planner asked for that do not become Ready.

Load decisions count only Ready replicas, and while a startup is pending
they only reduce. A replica that cannot be scheduled (no free GPU) or loads
slowly therefore holds a pool at its Ready size without any error. This
watch names that state, once per stall and then at a fixed interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from dynamo.planner.core.types import WorkerCounts

STALLED_STARTUP_WARN_SECONDS = 600.0
STALLED_STARTUP_REPEAT_SECONDS = 300.0


@dataclass
class StartupWatch:
    warn_after_s: float = STALLED_STARTUP_WARN_SECONDS
    repeat_s: float = STALLED_STARTUP_REPEAT_SECONDS
    _since: dict[str, float] = field(default_factory=dict)
    _warned_at: dict[str, float] = field(default_factory=dict)

    def observe(self, counts: WorkerCounts, now_s: float) -> list[str]:
        """Return one warning per pool whose startup has been pending too long."""
        warnings = []
        for pool, ready, pending in (
            ("prefill", counts.ready_num_prefill, counts.pending_num_prefill),
            ("decode", counts.ready_num_decode, counts.pending_num_decode),
        ):
            if not pending:
                self._since.pop(pool, None)
                self._warned_at.pop(pool, None)
                continue
            since = self._since.setdefault(pool, now_s)
            waited = now_s - since
            last: Optional[float] = self._warned_at.get(pool)
            if waited < self.warn_after_s or (
                last is not None and now_s - last < self.repeat_s
            ):
                continue
            self._warned_at[pool] = now_s
            warnings.append(
                f"{pool}: {pending} requested replica(s) not Ready after "
                f"{waited:.0f} s; capacity counts only the {ready or 0} Ready "
                "replica(s) and the pool cannot scale up until they start. "
                "Check the Pods for Pending (e.g. Insufficient nvidia.com/gpu) "
                "or a slow image pull or model load."
            )
        return warnings
