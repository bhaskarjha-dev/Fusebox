"""Interleaved-session benchmark statistics, quantiles, CV guard, and bootstrap CIs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimingSummary:
    """Distribution summary across 100 reps x 3 interleaved sessions."""

    reps_per_session: int
    sessions: int
    total_samples: int
    p20_ms: float
    p50_ms: float
    p80_ms: float
    mean_ms: float
    std_ms: float
    cv: float
    unstable: bool
    ci_low_ms: float
    ci_high_ms: float


@dataclass(frozen=True)
class RatioComparison:
    """Speedup/slowdown ratio (>1.0 means candidate is faster than baseline)."""

    candidate_name: str
    baseline_name: str
    ratio_p50: float
    ci_low: float
    ci_high: float
    bands_non_overlapping: bool
    verdict: str  # "win" | "loss" | "tie_overlapping" | "unstable"


def percentile_bootstrap_ci(
    values: list[float], *, n_resamples: int = 10000, seed: int = 42
) -> tuple[float, float]:
    """Compute 95% percentile bootstrap confidence interval for the sample median."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    medians = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(medians, [2.5, 97.5])
    return float(lo), float(hi)


def summarize_timings(
    samples_ms: list[float], *, reps_per_session: int = 100, sessions: int = 3
) -> TimingSummary:
    """Compute p20/p50/p80, CV stability flag, and 95% bootstrap CI."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    p20, p50, p80 = [float(x) for x in np.percentile(arr, [20.0, 50.0, 80.0])]
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    cv = std_val / max(1e-12, mean_val)
    ci_lo, ci_hi = percentile_bootstrap_ci(samples_ms)
    return TimingSummary(
        reps_per_session=reps_per_session,
        sessions=sessions,
        total_samples=arr.size,
        p20_ms=p20,
        p50_ms=p50,
        p80_ms=p80,
        mean_ms=mean_val,
        std_ms=std_val,
        cv=cv,
        unstable=cv > 0.05,
        ci_low_ms=ci_lo,
        ci_high_ms=ci_hi,
    )


def compare_against_baseline(
    candidate_samples_ms: list[float],
    baseline_samples_ms: list[float],
    *,
    candidate_name: str,
    baseline_name: str,
    n_resamples: int = 10000,
    seed: int = 42,
) -> RatioComparison:
    """Compute speedup ratio (baseline / candidate) with non-overlapping p20/p80 and CI checks."""
    cand_summary = summarize_timings(candidate_samples_ms)
    base_summary = summarize_timings(baseline_samples_ms)
    ratio = base_summary.p50_ms / max(1e-12, cand_summary.p50_ms)

    c_arr = np.asarray(candidate_samples_ms, dtype=np.float64)
    b_arr = np.asarray(baseline_samples_ms, dtype=np.float64)
    rng = np.random.default_rng(seed)
    c_idx = rng.integers(0, c_arr.size, size=(n_resamples, c_arr.size))
    b_idx = rng.integers(0, b_arr.size, size=(n_resamples, b_arr.size))
    boot_ratios = np.median(b_arr[b_idx], axis=1) / np.maximum(
        1e-12, np.median(c_arr[c_idx], axis=1)
    )
    ci_lo, ci_hi = [float(x) for x in np.percentile(boot_ratios, [2.5, 97.5])]

    non_overlapping = (cand_summary.p80_ms < base_summary.p20_ms) or (
        base_summary.p80_ms < cand_summary.p20_ms
    )

    if cand_summary.unstable or base_summary.unstable:
        verdict = "unstable"
    elif not non_overlapping:
        verdict = "tie_overlapping"
    elif ratio > 1.0:
        verdict = "win"
    else:
        verdict = "loss"

    return RatioComparison(
        candidate_name=candidate_name,
        baseline_name=baseline_name,
        ratio_p50=ratio,
        ci_low=ci_lo,
        ci_high=ci_hi,
        bands_non_overlapping=non_overlapping,
        verdict=verdict,
    )


def geometric_mean(values: list[float]) -> float:
    """Compute geometric mean of positive speed ratios."""
    valid = [v for v in values if v > 0.0 and math.isfinite(v)]
    if not valid:
        return 0.0
    return float(math.exp(sum(math.log(v) for v in valid) / len(valid)))
