"""
validate_ab_testing.py — Demonstrates ab_test_engine.py + experiment_simulator.py
together: runs the same validation checks used to confirm these modules
work correctly, so you can see it happen on your own machine.

Run: python -m scripts.validate_ab_testing
"""

from __future__ import annotations

import numpy as np

from src.experiments.ab_test_engine import run_ttest, run_mannwhitney, required_sample_size, correct_multiple_testing
from src.experiments.experiment_simulator import run_error_rate_simulation, print_simulation_table


def main() -> None:
    rng = np.random.default_rng(42)

    print("=" * 70)
    print("PART 1: Basic tests on a single simulated experiment (true effect = 2.0)")
    print("=" * 70)
    control = rng.normal(10, 3, size=1000)
    treatment = rng.normal(12, 3, size=1000)
    print(run_ttest(control, treatment).summary())
    print()
    print(run_mannwhitney(control, treatment).summary())

    print()
    print("=" * 70)
    print("PART 2: Power analysis")
    print("=" * 70)
    n_needed = required_sample_size(baseline_std=3.0, minimum_detectable_effect=1.0)
    print(f"To reliably detect an effect of 1.0 (given std=3.0), you need "
          f"~{n_needed} observations PER GROUP (alpha=0.05, power=0.80)")

    print()
    print("=" * 70)
    print("PART 3: Type I error rate check (true_effect=0 -- should be ~0.05)")
    print("=" * 70)
    points_null = run_error_rate_simulation(
        sample_sizes=[50, 200, 500], true_effect=0.0, control_mean=10.0, control_std=3.0,
        test_func=run_ttest, n_simulations=300,
    )
    print_simulation_table(points_null, is_null=True)

    print()
    print("=" * 70)
    print("PART 4: Power curve (true_effect=1.0 -- should cross 0.80 near n=143)")
    print("=" * 70)
    points_power = run_error_rate_simulation(
        sample_sizes=[30, 75, 143, 250], true_effect=1.0, control_mean=10.0, control_std=3.0,
        test_func=run_ttest, n_simulations=300,
    )
    print_simulation_table(points_power, is_null=False)

    print()
    print("=" * 70)
    print("PART 5: Multiple testing correction")
    print("=" * 70)
    p_values = [0.001, 0.02, 0.04, 0.20, 0.35, 0.60]
    corrected = correct_multiple_testing(p_values, method="fdr_bh")
    print(f"Raw p-values:      {p_values}")
    print(f"BH-adjusted:       {[round(p, 4) for p in corrected['p_adjusted']]}")
    print(f"Significant after correction: {corrected['reject']}")


if __name__ == "__main__":
    main()
