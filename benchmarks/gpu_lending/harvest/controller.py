# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Threshold lending controller, used unchanged offline and in the live loop."""

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass
class HoldController:
    """Decides how many GPUs the serving pool holds; the rest may be lent.

    hold(t) = min(capacity, ceil((1 + margin) * max demand over the trailing
    window_s seconds)). Demand is in GPUs and may be fractional.
    """

    capacity: int
    margin: float = 0.1
    window_s: int = 300
    _recent: deque = field(default_factory=deque, repr=False)

    def update(self, t_s, demand_gpus):
        while self._recent and self._recent[-1][1] <= demand_gpus:
            self._recent.pop()
        self._recent.append((t_s, demand_gpus))
        while self._recent[0][0] < t_s - self.window_s:
            self._recent.popleft()
        return min(self.capacity, math.ceil(self._recent[0][1] * (1.0 + self.margin) - 1e-9))


def hold_series(demand_gpus, capacity, margin=0.1, window_s=300):
    controller = HoldController(capacity, margin, window_s)
    return [controller.update(t, d) for t, d in enumerate(demand_gpus)]
