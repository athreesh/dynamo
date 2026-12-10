# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from benchmarks.gpu_lending.cycle import schema as s
from benchmarks.gpu_lending.report import tests_of_record as t
from benchmarks.gpu_lending.report.tests_of_record import paired_loss_bound


def cycle(recall_s=20.0, outcome=s.OK, triggered=True):
    c = s.CycleResult("c", "snapshot_restore", outcome=outcome)
    if triggered:
        c.marks.append(s.Mark(s.RECALL_TRIGGER, 0, 0))
        if outcome == s.OK:
            c.marks.append(s.Mark(s.RECALL_ENDPOINT, 0, int(recall_s * 1e9)))
    return c


def test_binomial_bounds_match_the_goal_figures():
    assert t.binomial_bounds(0, 299) == (0.0, pytest.approx(0.00997, abs=1e-5))
    assert t.binomial_bounds(1, 500)[1] == pytest.approx(0.00945, abs=1e-5)
    assert t.binomial_bounds(0, 200)[1] == pytest.approx(0.0149, abs=1e-4)
    lower, upper = t.binomial_bounds(1, 299)
    assert lower == pytest.approx(0.00017, abs=1e-5) and upper == pytest.approx(0.01577, abs=1e-5)
    assert t.binomial_bounds(0, 0) == (0.0, 1.0) and t.binomial_bounds(5, 5)[1] == 1.0


def test_failure_rate_passes_fails_or_straddles():
    assert t.failure_rate([cycle()] * 299)["verdict"] == t.PASS
    assert t.failure_rate([cycle()] * 499 + [cycle(outcome=s.FAILED)])["verdict"] == t.PASS
    assert t.failure_rate([cycle()] * 200)["verdict"] == t.INCONCLUSIVE  # too few to pass
    # One failure in 299: bounds 0.017% to 1.577% straddle 1%.
    assert t.failure_rate([cycle()] * 298 + [cycle(outcome=s.TIMEOUT)])["verdict"] == t.INCONCLUSIVE
    # A lend that failed before any recall was triggered is not a recall attempt.
    lend_failure = cycle(outcome=s.FAILED, triggered=False)
    result = t.failure_rate([cycle()] * 299 + [lend_failure])
    assert (result["triggered"], result["failures"], result["verdict"]) == (299, 0, t.PASS)
    # Eight failures in 299: the lower bound, 1.34%, excludes 1%.
    assert t.failure_rate([cycle()] * 291 + [cycle(outcome=s.FAILED)] * 8)["verdict"] == t.FAIL


def test_recall_share_counts_failures_after_the_trigger_and_ignores_lend_failures():
    cohort = [cycle(20)] * 98 + [cycle(61), cycle(outcome=s.TIMEOUT), cycle(outcome=s.FAILED, triggered=False)]
    result = t.recall_within(cohort)
    # 2 misses in 100 misses the 99% share, but the miss-rate lower bound (0.36%) does not exclude 1%.
    assert (result["triggered"], result["within"], result["verdict"]) == (100, 98, t.INCONCLUSIVE)
    assert t.recall_within([cycle(20)] * 92 + [cycle(90)] * 8)["verdict"] == t.FAIL
    assert t.recall_within([cycle(60.0)] * 99 + [cycle(90)])["verdict"] == t.PASS
    assert t.recall_within([])["verdict"] == t.INCONCLUSIVE


def test_paired_bound_matches_a_hand_calculation():
    control = [0.995, 0.994, 0.996, 0.995, 0.993]
    treatment = [0.993, 0.993, 0.995, 0.992, 0.992]
    mean, lower, upper = paired_loss_bound(control, treatment)
    assert mean == pytest.approx(0.0016)
    # sd of losses 0.000894, t(0.95, 4) = 2.1318 -> 0.0016 + 2.1318 * 0.000894 / sqrt(5)
    assert upper == pytest.approx(0.0016 + 2.1318 * 0.00089443 / math.sqrt(5), abs=2e-6)
    assert lower == pytest.approx(2 * mean - upper)
    assert paired_loss_bound([0.99], [0.98])[1:] == (-math.inf, math.inf)


def test_attainment_loss_needs_five_pairs_and_harvest_needs_reserved_time():
    control, treatment = [0.995, 0.994, 0.996, 0.995, 0.993], [0.993, 0.993, 0.995, 0.992, 0.992]
    assert t.attainment_loss(control, treatment)["verdict"] == t.PASS
    assert t.attainment_loss(control[:4], treatment[:4])["verdict"] == t.INCONCLUSIVE
    assert t.attainment_loss(control, [x - 0.01 for x in treatment])["verdict"] == t.FAIL
    noisy = [0.993, 0.980, 0.995, 0.975, 0.992]  # mean loss 0.76 points, bounds straddle 0.5
    assert t.attainment_loss(control, noisy)["verdict"] == t.INCONCLUSIVE
    assert t.harvest(31.0, 100.0)["verdict"] == t.PASS and t.harvest(29.9, 100.0)["verdict"] == t.FAIL
    assert t.harvest(1.0, 0.0)["verdict"] == t.INCONCLUSIVE


def test_overall_is_go_only_when_everything_passes():
    assert t.overall([t.PASS] * 4) == "go"
    assert t.overall([t.PASS, t.PASS, t.INCONCLUSIVE, t.PASS]) == "inconclusive"
    assert t.overall([t.PASS, t.FAIL, t.INCONCLUSIVE, t.PASS]) == "no-go"
    assert t.overall([]) == "inconclusive"
