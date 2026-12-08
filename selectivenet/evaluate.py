"""
Evaluation tables.   OWNERS: Reina (comparison_table), Divya (calibration_table, trained_vs_calibrated_matrix)
STATUS: first draft by Sruthilaya on the owners' behalf; Divya's two functions reviewed/edited 2026-12-08.
Mirrors the web page (docs/core.js).

Input is always the dict from `selectivenet.outputs.load_all()`:
    res = {'baseline': {'val': {...}, 'test': {...}, ...}, 'selectivenet': {0.7: {...}, ...}}   (missing models absent)
Every comparison is at the SAME calibrated coverage: threshold from the val split, applied to test.
"""
import pandas as pd

from . import metrics

NAN = float("nan")


def _score(model, split, kind):
    s = model[split]
    return s["sr"] if kind == "sr" else s["g_logit"]


def _at(model, c, kind, score_fn=None):
    """Calibrate on val, apply on test. Returns (coverage, risk, accept mask)."""
    val = _score(model, "val", kind) if score_fn is None else score_fn("val")
    test = _score(model, "test", kind) if score_fn is None else score_fn("test")
    tau = metrics.calibrate_threshold(val, c)
    cov, risk, acc = metrics.selective_metrics(test, model["test"]["err"], tau)
    return cov, risk, acc


def comparison_table(res, n_boot=1000):
    """One row per trained SelectiveNet target c: SR vs SelectiveNet g vs SR on SelectiveNet's f, risk in %."""
    base, rows = res["baseline"], []
    for c, sn in sorted(res["selectivenet"].items()):
        _, r_sr, a_sr = _at(base, c, "sr")
        _, r_sn, a_sn = _at(sn, c, "g")
        _, r_sf, _ = _at(sn, c, "sr")
        lo, hi = metrics.bootstrap_risk_diff(base["test"]["err"], a_sr, sn["test"]["err"], a_sn, n_boot)
        rows.append({"coverage c": c, "SR risk %": 100 * r_sr, "SelectiveNet (g) risk %": 100 * r_sn,
                     "relative improvement %": 100 * (r_sr - r_sn) / r_sr,
                     "SR - SN, 95% CI (points)": f"[{100 * lo:+.2f}, {100 * hi:+.2f}]",
                     "SR on SelectiveNet f risk %": 100 * r_sf})
    return pd.DataFrame(rows).round(2)


def calibration_table(res):
    """OWNER: Divya. Test coverage (%) before/after calibration. Baseline column is NaN until it is trained."""
    base, rows = res.get("baseline"), []
    for c, sn in sorted(res["selectivenet"].items()):
        raw = float((sn["test"]["g_logit"] >= 0).mean())          # paper's rule: g >= 0.5
        rows.append({"target c": c, "SelectiveNet, g >= 0.5": 100 * raw,
                     "SelectiveNet, calibrated": 100 * _at(sn, c, "g")[0],
                     "Softmax Response, calibrated": 100 * _at(base, c, "sr")[0] if base else NAN})
    return pd.DataFrame(rows).round(2)


def trained_vs_calibrated_matrix(res):
    """OWNER: Divya. Rows = coverage trained for, columns = coverage calibrated to, entries = test selective risk %.

    Last row (if the baseline exists): Softmax Response, one model calibrated to every coverage (the C5 alternative).
    """
    cols = sorted(res["selectivenet"])
    data = {f"calibrated to {c}": [100 * _at(res["selectivenet"][t], c, "g")[1] for t in cols] for c in cols}
    index = [f"trained for {t}" for t in cols]
    base = res.get("baseline")
    if base:
        for c in cols:
            data[f"calibrated to {c}"].append(100 * _at(base, c, "sr")[1])
        index.append("Softmax Response (one model)")
    return pd.DataFrame(data, index=index).round(2)
