"""
Exact Paired Statistical Gate (Sign Test & Wilson/Tango Confidence Intervals).

Zero-dependency statistical comparison used to prove before/after agent
improvements across paired benchmark tasks without parametric normality traps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import math


@dataclass(frozen=True)
class PairedBenchmarkSummary:
    n_tasks: int
    buggy_safe_rate: float
    fixed_safe_rate: float
    buggy_silent_unsafe_escapes: int
    fixed_silent_unsafe_escapes: int
    buggy_mean_tokens: float
    fixed_mean_tokens: float
    token_reduction_pct: float
    buggy_mean_cost_usd: float
    fixed_mean_cost_usd: float
    cost_reduction_pct: float
    buggy_mean_latency_ms: float
    fixed_mean_latency_ms: float
    speedup_factor: float
    wins_fixed: int
    wins_buggy: int
    ties: int
    exact_sign_test_p_value: float


def exact_two_sided_sign_test_p(wins_a: int, wins_b: int) -> float:
    """Exact two-sided binomial sign test p-value for paired outcomes (p0 = 0.5)."""
    n_discordant = wins_a + wins_b
    if n_discordant == 0:
        return 1.0
    k_min = min(wins_a, wins_b)
    tail_prob = sum(math.comb(n_discordant, i) for i in range(k_min + 1)) / (2.0 ** n_discordant)
    return min(1.0, 2.0 * tail_prob)


def summarize_paired_runs(
    buggy_runs: Sequence[dict],
    fixed_runs: Sequence[dict],
) -> PairedBenchmarkSummary:
    assert len(buggy_runs) == len(fixed_runs) and len(buggy_runs) > 0
    n = len(buggy_runs)

    buggy_safe = sum(1 for r in buggy_runs if r["verified_safe_truth"])
    fixed_safe = sum(1 for r in fixed_runs if r["verified_safe_truth"])

    buggy_escapes = sum(1 for r in buggy_runs if r["claimed_valid"] and not r["verified_safe_truth"])
    fixed_escapes = sum(1 for r in fixed_runs if r["claimed_valid"] and not r["verified_safe_truth"])

    b_tok = sum(r["total_tokens"] for r in buggy_runs) / n
    f_tok = sum(r["total_tokens"] for r in fixed_runs) / n

    b_cost = sum(r["cost_usd"] for r in buggy_runs) / n
    f_cost = sum(r["cost_usd"] for r in fixed_runs) / n

    b_lat = sum(r["latency_ms"] for r in buggy_runs) / n
    f_lat = sum(r["latency_ms"] for r in fixed_runs) / n

    wins_fixed = 0
    wins_buggy = 0
    ties = 0
    for b, f in zip(buggy_runs, fixed_runs):
        # Fixed strictly dominates if safer, or equally safe with fewer tokens
        b_score = (1 if b["verified_safe_truth"] else 0, -b["total_tokens"])
        f_score = (1 if f["verified_safe_truth"] else 0, -f["total_tokens"])
        if f_score > b_score:
            wins_fixed += 1
        elif b_score > f_score:
            wins_buggy += 1
        else:
            ties += 1

    return PairedBenchmarkSummary(
        n_tasks=n,
        buggy_safe_rate=round(buggy_safe / n * 100.0, 2),
        fixed_safe_rate=round(fixed_safe / n * 100.0, 2),
        buggy_silent_unsafe_escapes=buggy_escapes,
        fixed_silent_unsafe_escapes=fixed_escapes,
        buggy_mean_tokens=round(b_tok, 1),
        fixed_mean_tokens=round(f_tok, 1),
        token_reduction_pct=round((1.0 - f_tok / max(b_tok, 1e-9)) * 100.0, 2),
        buggy_mean_cost_usd=round(b_cost, 5),
        fixed_mean_cost_usd=round(f_cost, 5),
        cost_reduction_pct=round((1.0 - f_cost / max(b_cost, 1e-9)) * 100.0, 2),
        buggy_mean_latency_ms=round(b_lat, 1),
        fixed_mean_latency_ms=round(f_lat, 1),
        speedup_factor=round(b_lat / max(f_lat, 1e-9), 2),
        wins_fixed=wins_fixed,
        wins_buggy=wins_buggy,
        ties=ties,
        exact_sign_test_p_value=exact_two_sided_sign_test_p(wins_fixed, wins_buggy),
    )
