# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The four pre-registered tests, computed from cycle records and windows.

Each function returns the measured value, the bound where one applies, and
whether the fixed threshold is met. A cohort that cannot support a verdict
(too few cycles or windows) is reported as inconclusive, never as a pass.
"""

import math

from scipy import stats

from ..cycle import schema as s

PASS, FAIL, INCONCLUSIVE = "pass", "fail", "inconclusive"


def binomial_upper(failures, n, confidence=0.95):
    """One-sided exact (Clopper-Pearson) upper bound on a failure rate."""
    if n == 0:
        return 1.0
    if failures >= n:
        return 1.0
    return float(stats.beta.ppf(confidence, failures + 1, n - failures))


def recall_within(cycles, limit_s=60.0, share=0.99):
    """Test 1: at least share of triggered recalls reach the endpoint within limit_s.

    Every cycle that reached its recall trigger counts in the denominator; one
    that failed or timed out afterwards counts as not within the limit.
    """
    triggered = [c for c in cycles if c.at(s.RECALL_TRIGGER) is not None]
    if not triggered:
        return {"triggered": 0, "within": 0, "share": None, "verdict": INCONCLUSIVE}
    within = sum(1 for c in triggered if c.outcome == s.OK and c.recall_seconds <= limit_s)
    measured = within / len(triggered)
    return {"triggered": len(triggered), "within": within, "share": measured,
            "verdict": PASS if measured >= share else FAIL}  # fmt: skip


def failure_rate(cycles, limit=0.01, confidence=0.95):
    """Test 2: upper bound on the failure rate of a fresh cohort is at most limit.

    A failure is any cycle that did not end ok. A cohort too small to pass
    even with zero failures is inconclusive unless it has already failed.
    """
    n = len(cycles)
    failures = sum(1 for c in cycles if c.outcome != s.OK)
    upper = binomial_upper(failures, n, confidence)
    if upper <= limit:
        verdict = PASS
    elif binomial_upper(0, n, confidence) > limit and failures == 0:
        verdict = INCONCLUSIVE
    else:
        verdict = FAIL
    return {"cycles": n, "failures": failures, "upper": upper, "verdict": verdict}


def paired_loss_bound(control, treatment, confidence=0.95):
    """One-sided upper bound on mean attainment lost (control - treatment).

    Windows are paired; the bound is the Student-t upper limit on the mean
    difference. With one pair there is no bound.
    """
    losses = [c - t for c, t in zip(control, treatment, strict=True)]
    n = len(losses)
    mean = sum(losses) / n
    if n < 2:
        return mean, math.inf
    sd = math.sqrt(sum((x - mean) ** 2 for x in losses) / (n - 1))
    return mean, mean + stats.t.ppf(confidence, n - 1) * sd / math.sqrt(n)


def attainment_loss(control, treatment, limit=0.005, min_pairs=5):
    """Test 3: upper bound on attainment lost to lending is at most limit."""
    mean, upper = paired_loss_bound(control, treatment)
    verdict = INCONCLUSIVE if len(control) < min_pairs else PASS if upper <= limit else FAIL
    return {"pairs": len(control), "mean_loss": mean, "upper": upper, "verdict": verdict}


def harvest(productive_gpu_seconds, reserved_gpu_seconds, threshold=0.30):
    """Test 4: productive borrower GPU-seconds over reserved GPU-seconds."""
    if reserved_gpu_seconds <= 0:
        return {"ratio": None, "verdict": INCONCLUSIVE}
    ratio = productive_gpu_seconds / reserved_gpu_seconds
    return {"ratio": ratio, "verdict": PASS if ratio >= threshold else FAIL}


def overall(verdicts):
    """Go only if every test passes; no-go if any fails; otherwise inconclusive."""
    if any(v == FAIL for v in verdicts):
        return "no-go"
    return "go" if verdicts and all(v == PASS for v in verdicts) else "inconclusive"
