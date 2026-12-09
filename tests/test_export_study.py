"""Exporter for the Extension tab: the counting and pair maths on tiny synthetic data."""
import numpy as np

from selectivenet import export_study as ex


def _tag(n, seed, better):
    rng = np.random.RandomState(seed)
    y = rng.randint(0, 10, n); pred = np.where(rng.rand(n) < 0.9, y, (y + 1) % 10)
    err = (pred != y).astype(float)
    sr = rng.rand(n); g = sr if better else rng.rand(n)
    t = {"err": err, "sr": sr, "g": g, "g_logit": g}
    return {"val": t, "test": t}


def test_pair_stats_reports_direction_and_interval():
    b = _tag(4000, 0, True)
    s_same = {"val": b["val"], "test": b["test"]}
    st = ex.pair_stats(b, s_same, n_boot=50)
    assert abs(st["gap"]) < 1e-12 and st["ci"][0] <= 0 <= st["ci"][1]                    # identical scores: no difference
    s_bad = _tag(4000, 0, False); s_bad["test"]["err"] = b["test"]["err"]; s_bad["val"]["err"] = b["val"]["err"]
    worse = ex.pair_stats(b, s_bad, n_boot=50)
    assert worse["gap"] < 0 and worse["risk_sn"] > worse["risk_sr"]                      # random selector loses to a ranked one


def test_count_rescue_counts_only_damaged_conditions_of_the_two_arms():
    nan = float("nan")
    rows = [{"method": "Rescue", "kind": "noise", "arm": "clean-trained", "risk": 0.1, "risk_matched_SR": 0.2, "risk_matched_SN": 0.3},
            {"method": "Rescue", "kind": "noise", "arm": "corrupted-trained", "risk": 0.1, "risk_matched_SR": 0.05, "risk_matched_SN": 0.3},
            {"method": "Rescue", "kind": "clean", "arm": "clean-trained", "risk": 0.0, "risk_matched_SR": 1.0, "risk_matched_SN": 1.0},
            {"method": "Rescue", "kind": "blur", "arm": "long-trained", "risk": 0.0, "risk_matched_SR": 1.0, "risk_matched_SN": 1.0},
            {"method": "Rescue", "kind": "blur", "arm": "clean-trained", "risk": nan, "risk_matched_SR": 0.2, "risk_matched_SN": 0.2},
            {"method": "SN", "kind": "noise", "arm": "clean-trained", "risk": 0.0, "risk_matched_SR": 1.0, "risk_matched_SN": 1.0}]
    assert ex.count_rescue(rows) == {"n": 3, "beats_sr": 1, "beats_sn": 2, "beats_both": 1}
