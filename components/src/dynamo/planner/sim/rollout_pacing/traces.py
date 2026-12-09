# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic load traces in replica-capacity units (1.0 = one replica at its SLA).

These are synthetic shapes, not customer data (requirements v3, section 1.2).
Diurnal load peaks at 15:00 and bottoms out at 03:00. Bursty load adds
Poisson bursts on top of a diurnal base.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DAY_S = 86_400


@dataclass(frozen=True)
class TraceSpec:
    kind: str  # "diurnal" or "bursty"
    ratio: float  # diurnal peak / trough
    bursts_per_hour: float = 0.0
    noise_cv: float = 0.05
    days: int = 3  # day 1 warms the predictor; day 2 starts + 12 h windows end on day 3

    @property
    def name(self) -> str:
        if self.kind == "bursty":
            return f"bursty-r{self.ratio:g}-b{self.bursts_per_hour:g}"
        return f"diurnal-r{self.ratio:g}"


def make_trace(
    spec: TraceSpec, peak: float, seed: int, tick_s: float = 10.0
) -> np.ndarray:
    """Load per tick for ``spec.days`` days. The diurnal peak is ``peak``."""
    if spec.kind not in ("diurnal", "bursty"):
        raise ValueError(f"unknown trace kind {spec.kind!r}")
    rng = np.random.default_rng(seed)
    n = int(spec.days * DAY_S / tick_s)
    t = np.arange(n) * tick_s
    amp = (spec.ratio - 1) / (spec.ratio + 1)
    load = peak * (1 + amp * np.cos(2 * math.pi * (t - 15 * 3600) / DAY_S)) / (1 + amp)

    # Lognormal noise with mean 1, held for a minute at a time.
    per_min = max(1, int(round(60 / tick_s)))
    sigma = math.sqrt(math.log(1 + spec.noise_cv**2))
    noise = rng.lognormal(-(sigma**2) / 2, sigma, size=n // per_min + 1)
    load = load * np.repeat(noise, per_min)[:n]

    if spec.kind == "bursty" and spec.bursts_per_hour > 0:
        hours = spec.days * DAY_S / 3600
        for _ in range(rng.poisson(spec.bursts_per_hour * hours)):
            start = rng.uniform(0, spec.days * DAY_S)
            length = rng.uniform(5, 20) * 60
            lo, hi = int(start / tick_s), int((start + length) / tick_s)
            load[lo:hi] *= rng.uniform(1.5, 2.5)
    return load
