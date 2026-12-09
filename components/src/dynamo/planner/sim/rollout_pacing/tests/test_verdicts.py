# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweep grids and the verdict rules of decisions D006, D007 and S002."""

import pandas as pd
import pytest

from dynamo.planner.sim.rollout_pacing.report import c_beats_b, dominated_by_static
from dynamo.planner.sim.rollout_pacing.sweep import gpu_cap, paced_arms, static_arms

pytestmark = [
    pytest.mark.planner,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


def test_arm_grids():
    assert len(static_arms()) == 42 and len(paced_arms()) == 36
    assert {a.floor_cap for a in paced_arms()} == {"desired", "spec"}


@pytest.mark.parametrize(
    "headroom,expected", [("0", 10), ("1", 11), ("25%", 13), ("inf", None)]
)
def test_gpu_cap(headroom, expected):
    assert gpu_cap(10, headroom) == expected


def _row(sla, completion, gpu):
    return pd.Series({"sla_min": sla, "completion_min": completion, "surge_gpu_h": gpu})


@pytest.mark.parametrize(
    "c,b,expected",
    [
        ((1.083, 8, 1), (1.0, 10, 1), ""),  # S002: more SLA minutes never wins on time
        ((1.0, 8, 1), (1.0, 10, 1), "time"),
        ((1.0, 9.5, 1), (1.0, 10, 1), ""),  # 0.5 min < 1 min threshold
        ((1.0, 10, 0.5), (1.0, 10, 1), "gpu"),
        ((0.5, 30, 3), (1.0, 10, 1), "sla"),
        ((0.95, 30, 3), (1.0, 10, 1), ""),  # 0.05 min < 0.1 min threshold
    ],
)
def test_c_beats_b(c, b, expected):
    assert c_beats_b(_row(*c), _row(*b), "sla_min") == expected


def test_dominated_by_static():
    statics = pd.DataFrame(
        [{"sla_min": 0.0, "completion_min": 9.0, "surge_gpu_h": 1.0}]
    )
    assert dominated_by_static(_row(0.0, 10, 1.0), statics, "sla_min")
    assert not dominated_by_static(_row(0.0, 8, 1.0), statics, "sla_min")
