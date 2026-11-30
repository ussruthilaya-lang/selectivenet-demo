"""
Selective-prediction metrics.   OWNER: Reina

Working versions lifted from explainer.ipynb so the pipeline runs end to end.
Reina: review, extend (e.g. add AURC variants / extra tests in tests/test_core.py), and own this file.
All functions are pure numpy.
"""
import math

import numpy as np


def calibrate_threshold(scores, c):
    """Threshold tau so that a fraction c of `scores` satisfies score >= tau (the 100*(1-c) percentile)."""
    return float(np.quantile(scores, 1.0 - c))


def selective_metrics(scores, err, tau):
    """Hard rule g(x)=1[score>=tau]. Returns (coverage, selective risk, boolean accept mask)."""
    accept = scores >= tau
    coverage = accept.mean()
    risk = err[accept].mean() if accept.any() else float("nan")
    return float(coverage), float(risk), accept


def risk_coverage_curve(scores, err):
    """Accept from most to least confident. Returns (coverages, selective risks), both shape (n,)."""
    order = np.argsort(-scores, kind="stable")
    cum_err = np.cumsum(err[order])
    k = np.arange(1, len(err) + 1)
    return k / len(err), cum_err / k


def aurc(scores, err):
    """Area under the risk-coverage curve (lower is better)."""
    _, risk = risk_coverage_curve(scores, err)
    return float(risk.mean())


def hoeffding_eps(n, delta=0.05):
    """Half-width of the coverage guarantee: sqrt(ln(2/delta) / (2n))."""
    return math.sqrt(math.log(2 / delta) / (2 * n))


def bootstrap_risk_diff(err_a, acc_a, err_b, acc_b, n_boot=1000, seed=0):
    """95% bootstrap interval for risk(a) - risk(b), resampling test images with thresholds held fixed."""
    rng = np.random.RandomState(seed)
    n = len(err_a)
    diffs = []
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        diffs.append(err_a[i][acc_a[i]].mean() - err_b[i][acc_b[i]].mean())
    return np.percentile(diffs, [2.5, 97.5])
