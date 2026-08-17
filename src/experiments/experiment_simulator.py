"""
experiment_simulator.py — Generate synthetic A/B experiments with KNOWN
ground truth, to validate ab_test_engine.py and empirically demonstrate
Type I / Type II error rates.

WHY THIS MODULE EXISTS:
Every causal/statistical module in this project has been validated the
same way: construct data with a known true answer, confirm the method
recovers it. This module formalizes that pattern specifically for A/B
testing, and produces two genuinely useful, portfolio-relevant outputs:

1. TYPE I ERROR CHECK: simulate experiments where there is NO true effect
   (control and treatment come from the identical distribution), run the
   test many times, and measure how often it wrongly claims significance.
   This should land close to alpha (5% by default) — if it's much higher,
   the test is producing too many false positives; if much lower, it's
   overly conservative.

2. POWER CURVE: simulate experiments where a REAL effect exists, across a
   range of sample sizes, and measure how often the test correctly
   detects it. This should climb toward 1.0 as sample size grows, and
   should cross 80% power near the sample size required_sample_size()
   predicts — a direct empirical check that the power analysis formula
   in ab_test_engine.py is actually trustworthy, not just theoretically
   correct.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.experiments.ab_test_engine import ABTestResult


def simulate_experiment(
    n_per_group: int,
    control_mean: float,
    control_std: float,
    true_effect: float,
    skewed: bool = False,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one simulated (control, treatment) pair with a KNOWN true
    effect. skewed=True uses an exponential distribution (right-skewed,
    like unit_sales) instead of normal — useful for testing whether
    Mann-Whitney holds up better than the t-test on non-normal data.
    """
    rng = np.random.default_rng(seed)
    if skewed:
        control = rng.exponential(control_std, n_per_group) + (control_mean - control_std)
        treatment = rng.exponential(control_std, n_per_group) + (control_mean - control_std) + true_effect
    else:
        control = rng.normal(control_mean, control_std, n_per_group)
        treatment = rng.normal(control_mean + true_effect, control_std, n_per_group)
    return control, treatment


@dataclass
class SimulationPoint:
    n_per_group: int
    proportion_significant: float  # = Type I error rate if true_effect=0, else = empirical power


def run_error_rate_simulation(
    sample_sizes: list[int],
    true_effect: float,
    control_mean: float,
    control_std: float,
    test_func,
    n_simulations: int = 300,
    alpha: float = 0.05,
    skewed: bool = False,
) -> list[SimulationPoint]:
    """Run n_simulations independent experiments at each sample size, and
    record what fraction come back significant.

    true_effect=0.0 -> this fraction IS the empirical Type I error rate.
    true_effect!=0.0 -> this fraction IS the empirical power (1 - Type II
    error rate) at that sample size.
    """
    points = []
    for n in sample_sizes:
        n_significant = 0
        for sim in range(n_simulations):
            control, treatment = simulate_experiment(
                n, control_mean, control_std, true_effect, skewed=skewed, seed=None
            )
            result: ABTestResult = test_func(control, treatment)
            if result.p_value < alpha:
                n_significant += 1
        points.append(SimulationPoint(n_per_group=n, proportion_significant=n_significant / n_simulations))
    return points


def print_simulation_table(points: list[SimulationPoint], is_null: bool) -> None:
    label = "Type I error rate (want ~= alpha)" if is_null else "Power (want -> 1.0 as n grows)"
    print(f"{'n per group':>12} | {label}")
    print("-" * 45)
    for p in points:
        print(f"{p.n_per_group:>12} | {p.proportion_significant:.3f}")
