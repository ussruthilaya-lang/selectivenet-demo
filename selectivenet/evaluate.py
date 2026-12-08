"""
Evaluation tables.   OWNER: Reina   (STATUS: implemented; verdicts wait for all four models)

Input is always the dict from `selectivenet.outputs.load_all()`:

    res = {'baseline': {'val': {...}, 'test': {...}, ...},
           'selectivenet': {0.7: {...}, 0.8: {...}, 0.9: {...}}}     # missing models are simply absent

Ported from explainer.ipynb: cells 30 (calibration check), 35 (comparison table), 39 (trained-vs-calibrated matrix).
Every comparison is at the SAME calibrated coverage: thresholds are set on the 5,000 val images
(labels unused) and applied unchanged to the 10,000 test images.

If the baseline has not been trained yet, the columns that need it are NaN (or "n/a") instead of failing,
so the tables can be looked at while teammates are still training.
"""
import numpy as np
import pandas as pd

from . import metrics


def _calibrated(model, key, c):
    """
    Calibrate one model's score `key` ('g_logit' or 'sr') on val to coverage c, then apply it to test.

    Returns:
        (test coverage, test selective risk, boolean accept mask over the test set)
    """
    tau = metrics.calibrate_threshold(model["val"][key], c)
    return metrics.selective_metrics(model["test"][key], model["test"]["err"], tau)


def comparison_table(res, n_boot=1000):
    """
    One row per trained SelectiveNet target coverage c, thresholds calibrated on val and applied to test.

    Columns (match explainer.ipynb cell 35):
        'coverage c', 'SR risk %', 'SelectiveNet (g) risk %', 'relative improvement %',
        'SR - SN, 95% CI (points)', 'SR on SelectiveNet f risk %'
    The last column (SR on SelectiveNet's own f) separates "better selector g" from "better representation".

    Returns:
        pandas.DataFrame, rounded to 2 decimals.
    """
    base = res["baseline"]
    rows = []
    for c, snet in sorted(res["selectivenet"].items()):
        _, r_sn, a_sn = _calibrated(snet, "g_logit", c)     # SelectiveNet, deciding with its head g
        _, r_snf, _ = _calibrated(snet, "sr", c)            # same network, deciding with confidence instead
        if base is not None:
            _, r_sr, a_sr = _calibrated(base, "sr", c)      # baseline: ordinary classifier + confidence
            lo, hi = metrics.bootstrap_risk_diff(base["test"]["err"], a_sr, snet["test"]["err"], a_sn,
                                                 n_boot=n_boot)
            improvement = 100 * (r_sr - r_sn) / r_sr
            ci = f"[{100 * lo:.2f}, {100 * hi:.2f}]"
        else:
            r_sr, improvement, ci = np.nan, np.nan, "n/a (no baseline yet)"
        rows.append({"coverage c": c,
                     "SR risk %": 100 * r_sr,
                     "SelectiveNet (g) risk %": 100 * r_sn,
                     "relative improvement %": improvement,
                     "SR - SN, 95% CI (points)": ci,
                     "SR on SelectiveNet f risk %": 100 * r_snf})
    return pd.DataFrame(rows).round(2)


def calibration_table(res):
    """
    Test coverage before/after calibration (explainer.ipynb cell 30):
    'target c', 'SelectiveNet, g >= 0.5', 'SelectiveNet, calibrated', 'Softmax Response, calibrated'.

    The Hoeffding half-width for the calibration set size is stored in `df.attrs['hoeffding_eps']`:
    with 95% probability the calibrated test coverage should be within c +/- eps.
    """
    base = res["baseline"]
    rows = []
    n_val = None
    for c, snet in sorted(res["selectivenet"].items()):
        n_val = len(snet["val"]["err"])
        raw_cov = float((snet["test"]["g_logit"] >= 0).mean())   # paper's rule g(x) >= 0.5  <=>  logit >= 0
        cal_cov, _, _ = _calibrated(snet, "g_logit", c)
        sr_cov = _calibrated(base, "sr", c)[0] if base is not None else np.nan
        rows.append({"target c": c,
                     "SelectiveNet, g >= 0.5": raw_cov,
                     "SelectiveNet, calibrated": cal_cov,
                     "Softmax Response, calibrated": sr_cov})
    df = pd.DataFrame(rows).round(4)
    if n_val:
        df.attrs["hoeffding_eps"] = metrics.hoeffding_eps(n_val)
    return df


def trained_vs_calibrated_matrix(res, calibrate_to=None):
    """
    Rows = coverage trained for, columns = coverage calibrated to, entries = test selective risk % (cell 39).

    Args:
        calibrate_to: coverages for the columns; defaults to the trained coverages that are present.
    """
    trained = sorted(res["selectivenet"])
    cols = sorted(calibrate_to) if calibrate_to is not None else trained
    matrix = pd.DataFrame(index=[f"trained c={c}" for c in trained],
                          columns=[f"calibrated to {c}" for c in cols], dtype=float)
    for tc in trained:
        for cc in cols:
            _, risk, _ = _calibrated(res["selectivenet"][tc], "g_logit", cc)
            matrix.loc[f"trained c={tc}", f"calibrated to {cc}"] = 100 * risk
    if res.get("baseline") is not None:   # extra row (Divya's review): one Softmax Response model serves every column
        for cc in cols:
            matrix.loc["Softmax Response (one model)", f"calibrated to {cc}"] = 100 * _calibrated(res["baseline"], "sr", cc)[1]
    return matrix.round(2)
