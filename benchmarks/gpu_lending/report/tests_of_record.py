# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The four pre-registered tests, computed from cycle records and windows.

A test passes when its bound is inside the threshold, fails when the opposite
bound excludes the threshold, and is inconclusive when the uncertainty spans
it or the cohort is too small. Inconclusive is never reported as a pass or a
failure.
"""

import math

from scipy import stats

from ..cycle import schema as s

PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"


def binomial_bounds(failures, n, confidence=0.95):
    """One-sided exact (Clopper-Pearson) lower and upper bounds on a rate."""
    if n == 0:
        return 0.0, 1.0
    lower = float(stats.beta.ppf(1 - confidence, failures, n - failures + 1)) if failures else 0.0
    upper = float(stats.beta.ppf(confidence, failures + 1, n - failures)) if failures < n else 1.0
    return lower, upper


def judge(lower, upper, limit):
    """Pass if the upper bound is within the limit, fail if the lower bound is beyond it."""
    return PASS if upper <= limit else FAIL if lower > limit else INCONCLUSIVE


def triggered(cycles):
    """The population of both recall tests: cycles that reached a recall trigger.

    A lend that failed before any recall was asked for is not a recall
    attempt. Injected-fault cycles are reported separately; exclude them
    before calling.
    """
    return [c for c in cycles if c.at(s.RECALL_TRIGGER) is not None]


def recall_within(cycles, limit_s=60.0, share=0.99):
    """Test 1: at least share of triggered recalls reach the endpoint within limit_s.

    A recall that failed or timed out counts as a miss. The measured share
    decides a pass; a miss of the threshold is a failure only when the lower
    bound on the miss rate excludes it.
    """
    attempts = triggered(cycles)
    if not attempts:
        return {"triggered": 0, "within": 0, "share": None, "verdict": INCONCLUSIVE}
    within = sum(1 for c in attempts if c.outcome == s.OK and c.recall_seconds <= limit_s)
    measured = within / len(attempts)
    miss_lower, _ = binomial_bounds(len(attempts) - within, len(attempts))
    verdict = PASS if measured >= share else FAIL if miss_lower > 1 - share else INCONCLUSIVE
    return {"triggered": len(attempts), "within": within, "share": measured, "verdict": verdict}


def failure_rate(cycles, limit=0.01, confidence=0.95):
    """Test 2: the failure rate of triggered recalls, judged by its exact bounds.

    A failure is a triggered recall that did not end ok.
    """
    attempts = triggered(cycles)
    failures = sum(1 for c in attempts if c.outcome != s.OK)
    lower, upper = binomial_bounds(failures, len(attempts), confidence)
    return {"triggered": len(attempts), "failures": failures, "lower": lower, "upper": upper,
            "verdict": judge(lower, upper, limit)}  # fmt: skip


def paired_loss_bound(control, treatment, confidence=0.95):
    """Mean attainment lost (control - treatment) with one-sided lower and upper bounds.

    Windows are paired; the bounds are Student-t limits on the mean
    difference. With one pair there are no bounds.
    """
    losses = [c - t for c, t in zip(control, treatment, strict=True)]
    n = len(losses)
    mean = sum(losses) / n
    if n < 2:
        return mean, -math.inf, math.inf
    sd = math.sqrt(sum((x - mean) ** 2 for x in losses) / (n - 1))
    half = stats.t.ppf(confidence, n - 1) * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def attainment_loss(control, treatment, limit=0.005, min_pairs=5):
    """Test 3: attainment lost to lending, judged by its paired bounds."""
    mean, lower, upper = paired_loss_bound(control, treatment)
    verdict = INCONCLUSIVE if len(control) < min_pairs else judge(lower, upper, limit)
    return {"pairs": len(control), "mean_loss": mean, "lower": lower, "upper": upper, "verdict": verdict}


def harvest(productive_gpu_seconds, reserved_gpu_seconds, threshold=0.30):
    """Test 4: productive borrower GPU-seconds over reserved GPU-seconds.

    A measured total with no sampling bound, so it either meets the threshold or not.
    """
    if reserved_gpu_seconds <= 0:
        return {"ratio": None, "verdict": INCONCLUSIVE}
    ratio = productive_gpu_seconds / reserved_gpu_seconds
    return {"ratio": ratio, "verdict": PASS if ratio >= threshold else FAIL}


def overall(verdicts):
    """Go only if every test passes; no-go if any fails; otherwise inconclusive."""
    if any(v == FAIL for v in verdicts):
        return "no-go"
    return "go" if verdicts and all(v == PASS for v in verdicts) else "inconclusive"
