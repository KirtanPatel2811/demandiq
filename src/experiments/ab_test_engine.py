"""
ab_test_engine.py — Frequentist A/B test analysis engine.

WHY THIS MODULE, AFTER THE CAUSAL WORK:
Phase 3 answered "did a promotion that already happened work" using
observational data (DiD, SCM, uplift meta-learners) — powerful, but
always fighting confounding since promotions weren't randomly assigned.
A/B testing is the other half of experimentation: PROSPECTIVELY randomize
treatment, so causal inference doesn't need to fight confounding at all
— randomization guarantees treatment and control are comparable in
expectation, observed confounders and unobserved ones alike. This module
analyzes the RESULTS of such a randomized test once it's been run.

CORE ANALYSES:
- Power analysis: BEFORE running a test, how many samples are needed to
  reliably detect an effect of a given size? Underpowered tests waste
  time reaching no conclusion; overpowered tests waste money continuing
  to run past the point where the answer was already clear.
- Two-sample t-test (Welch's, unequal variance): standard test for
  comparing means of a continuous metric between variant A and B.
- Mann-Whitney U test: non-parametric alternative when the metric isn't
  approximately normal (e.g. heavily skewed unit_sales, per Phase 1's
  EDA) — doesn't assume equal variance or a normal distribution shape.
- Multiple testing correction: running many simultaneous tests (e.g. one
  per store, or one per metric) inflates the false-positive rate unless
  corrected — Bonferroni (conservative, controls family-wise error) and
  Benjamini-Hochberg (less conservative, controls false discovery rate)
  are both provided.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower


def required_sample_size(
    baseline_std: float,
    minimum_detectable_effect: float,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """How many observations PER GROUP are needed to reliably detect
    minimum_detectable_effect (in the metric's raw units), given the
    metric's baseline standard deviation.

    WHY THIS MATTERS BEFORE RUNNING A TEST: effect size here is expressed
    via Cohen's d (effect / std) since that's what power analysis needs.
    A smaller MDE or noisier metric (larger std) both require more
    samples — this function makes that tradeoff concrete before spending
    real time/budget on a test that might be underpowered to detect
    anything useful.
    """
    effect_size = minimum_detectable_effect / baseline_std
    analysis = TTestIndPower()
    n = analysis.solve_power(effect_size=effect_size, alpha=alpha, power=power, ratio=1.0)
    return int(np.ceil(n))


@dataclass
class ABTestResult:
    test_name: str
    control_mean: float
    treatment_mean: float
    effect: float
    effect_pct: float
    p_value: float
    ci_low: float
    ci_high: float
    n_control: int
    n_treatment: int

    def summary(self) -> str:
        sig = "significant" if self.p_value < 0.05 else "NOT significant"
        return (
            f"{self.test_name}\n"
            f"  Control: {self.control_mean:.3f} (n={self.n_control}) | "
            f"Treatment: {self.treatment_mean:.3f} (n={self.n_treatment})\n"
            f"  Effect: {self.effect:+.3f} ({self.effect_pct:+.1%} relative), "
            f"{sig} (p={self.p_value:.4f})\n"
            f"  95% CI on effect: [{self.ci_low:.3f}, {self.ci_high:.3f}]"
        )


def run_ttest(control: np.ndarray, treatment: np.ndarray) -> ABTestResult:
    """Welch's t-test (unequal variance) — the safer default over Student's
    t-test, since assuming equal variance between control and treatment is
    an extra assumption that's often not true and costs little to avoid.
    """
    control, treatment = np.asarray(control), np.asarray(treatment)
    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)

    control_mean, treatment_mean = control.mean(), treatment.mean()
    effect = treatment_mean - control_mean

    se = np.sqrt(control.var(ddof=1) / len(control) + treatment.var(ddof=1) / len(treatment))
    df = (control.var(ddof=1) / len(control) + treatment.var(ddof=1) / len(treatment)) ** 2 / (
        (control.var(ddof=1) / len(control)) ** 2 / (len(control) - 1)
        + (treatment.var(ddof=1) / len(treatment)) ** 2 / (len(treatment) - 1)
    )
    t_crit = stats.t.ppf(0.975, df)
    ci_low, ci_high = effect - t_crit * se, effect + t_crit * se

    return ABTestResult(
        test_name="Welch's t-test", control_mean=control_mean, treatment_mean=treatment_mean,
        effect=effect, effect_pct=(effect / control_mean if control_mean != 0 else float("nan")),
        p_value=p_value, ci_low=ci_low, ci_high=ci_high,
        n_control=len(control), n_treatment=len(treatment),
    )


def run_mannwhitney(control: np.ndarray, treatment: np.ndarray) -> ABTestResult:
    """Mann-Whitney U test — tests whether treatment values tend to be
    larger/smaller than control values, WITHOUT assuming a normal
    distribution or equal variance. Preferred over the t-test for metrics
    like unit_sales that are heavily right-skewed (Phase 1 EDA: mean 8.2,
    std 31.6) — the t-test's p-value can be unreliable on such skewed
    data with moderate sample sizes, while Mann-Whitney has no such
    distributional assumption.

    NOTE: Mann-Whitney tests whether one distribution is stochastically
    greater than the other, not literally "difference in means" — we
    still report the difference in means alongside it for interpretability,
    but the p-value itself answers a subtly different question than the
    t-test's.
    """
    control, treatment = np.asarray(control), np.asarray(treatment)
    u_stat, p_value = stats.mannwhitneyu(treatment, control, alternative="two-sided")

    control_mean, treatment_mean = control.mean(), treatment.mean()
    effect = treatment_mean - control_mean

    rng = np.random.default_rng(0)
    n_boot = 2000
    boot_effects = np.empty(n_boot)
    for i in range(n_boot):
        c_sample = rng.choice(control, size=len(control), replace=True)
        t_sample = rng.choice(treatment, size=len(treatment), replace=True)
        boot_effects[i] = t_sample.mean() - c_sample.mean()
    ci_low, ci_high = np.percentile(boot_effects, [2.5, 97.5])

    return ABTestResult(
        test_name="Mann-Whitney U test", control_mean=control_mean, treatment_mean=treatment_mean,
        effect=effect, effect_pct=(effect / control_mean if control_mean != 0 else float("nan")),
        p_value=p_value, ci_low=ci_low, ci_high=ci_high,
        n_control=len(control), n_treatment=len(treatment),
    )


def correct_multiple_testing(p_values: list[float], method: str = "fdr_bh", alpha: float = 0.05) -> dict:
    """Adjust p-values for running multiple simultaneous tests.

    method="bonferroni": controls the family-wise error rate (probability
    of ANY false positive) — conservative, appropriate when even one
    false positive is costly.
    method="fdr_bh" (Benjamini-Hochberg): controls the false discovery
    rate (expected PROPORTION of false positives among rejected tests) —
    less conservative, more common for exploratory multi-store/multi-item
    analysis where some false positives are tolerable if the overall
    discovery rate stays controlled.
    """
    reject, p_adjusted, _, _ = multipletests(p_values, alpha=alpha, method=method)
    return {"reject": reject.tolist(), "p_adjusted": p_adjusted.tolist(), "method": method}
