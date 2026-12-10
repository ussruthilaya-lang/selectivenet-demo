"""
Numbers for the page's Extension tab, computed from results/ (nothing typed by hand):  python -m selectivenet.export_study

Writes docs/data/study.json with
    damage   mean risk / share answered under each damage type, clean-trained vs damage-trained models (thresholds fixed on clean data)
    pairs    baseline-vs-SelectiveNet at 90% coverage on clean test images for every pair of runs we have, with a bootstrap interval
    helper   SelectiveNet with and without the helper head (clean images)
    rescue   in how many damaged conditions the "rescue" rule beats confidence / SelectiveNet answering the same number of images
    noise    share answered at the worst noise level in the first run's models vs the second run's (does the ordering repeat?)
"""
import csv
import json
import re
from pathlib import Path

import numpy as np

from . import metrics
from .config import RESULTS_DIR, ROOT
from .outputs import load_tag
from .study_analysis import analyse, load_study, summary

PAIRS = [("Sruthilaya, seed 1, 40 epochs", "baseline_s1", "selectivenet_c0.9_s1"),
         ("Sruthilaya, seed 2, 40 epochs", "baseline_s2", "selectivenet_c0.9_s2"),
         ("Reina, seed 42, 40 epochs", "baseline_srerun", "selectivenet_c0.9_reina"),
         ("Divya (with Reina's baseline), seed 42, 40 epochs", "baseline_srerun", "selectivenet_c0.9_srerun"),
         ("Sruthilaya, 300 epochs (paper length)", "baseline_ep300_s1", "selectivenet_c0.9_ep300_s1")]


def pair_stats(b, s, c=0.9, n_boot=1000):
    """b, s: load_tag() dicts of a baseline and a SelectiveNet. Risk (error among answered) at coverage c, thresholds from the validation images."""
    tsr = metrics.calibrate_threshold(b["val"]["sr"], c)
    tg = metrics.calibrate_threshold(s["val"]["g"], c)
    tf = metrics.calibrate_threshold(s["val"]["sr"], c)
    _, r_sr, a_sr = metrics.selective_metrics(b["test"]["sr"], b["test"]["err"], tsr)
    _, r_sn, a_sn = metrics.selective_metrics(s["test"]["g"], s["test"]["err"], tg)
    _, r_f, _ = metrics.selective_metrics(s["test"]["sr"], s["test"]["err"], tf)
    lo, hi = metrics.bootstrap_risk_diff(b["test"]["err"], a_sr, s["test"]["err"], a_sn, n_boot=n_boot)
    return {"risk_sr": r_sr, "risk_sn": r_sn, "risk_sr_on_f": r_f, "gap": r_sr - r_sn, "ci": [float(lo), float(hi)],
            "full_err_base": float(b["test"]["err"].mean()), "full_err_sn": float(s["test"]["err"].mean())}


def count_rescue(rows):
    """Over every damaged condition (not clean) of the clean- and damage-trained arms: how often does the rescue rule's risk beat
    plain confidence / plain SelectiveNet answering the same number of images?"""
    sel = [r for r in rows if r["method"] == "Rescue" and r["kind"] != "clean" and r["arm"] in ("clean-trained", "corrupted-trained")]
    ok = lambda r, k: not np.isnan(r["risk"]) and r["risk"] < r[k]       # noqa: E731
    return {"n": len(sel), "beats_sr": sum(ok(r, "risk_matched_SR") for r in sel), "beats_sn": sum(ok(r, "risk_matched_SN") for r in sel),
            "beats_both": sum(ok(r, "risk_matched_SR") and ok(r, "risk_matched_SN") for r in sel)}


def build(results_dir=RESULTS_DIR):
    rd = Path(results_dir)
    rows = analyse(load_study(rd / "study"))
    summ = summary(rows)
    kinds = ["noise", "blur", "occlusion", "mist"]
    damage = {"kinds": kinds, "arms": {}}
    for r in summ:
        if r["kind"] in kinds and r["method"] in ("SR", "SN") and r["arm"] in ("clean-trained", "corrupted-trained"):
            damage["arms"].setdefault(r["arm"], {}).setdefault(r["method"], {})[r["kind"]] = {"coverage": r["coverage"], "risk": r["risk"]}
    pairs = []
    for label, tb, ts in PAIRS:
        if (rd / tb / "test.npz").exists() and (rd / ts / "test.npz").exists():
            b, s = load_tag(tb, rd), load_tag(ts, rd)
            pairs.append({"label": label, "epochs": s["meta"].get("epochs"), "seed": s["meta"].get("seed"), **pair_stats(b, s)})
    clean = {(r["arm"], r["method"]): r["risk"] for r in rows if r["kind"] == "clean"}
    helper = {"with": clean.get(("clean-trained", "SN")), "with_sr_on_f": clean.get(("clean-trained", "SR_on_f")),
              "without": clean.get(("no-helper", "SN")), "without_sr_on_f": clean.get(("no-helper", "SR_on_f"))}
    out = {"coverage": 0.9, "damage": damage, "pairs": pairs, "helper": helper, "rescue": count_rescue(rows)}
    from .config import MAIN_TAGS                                    # the same model scored two ways at 80% coverage (Reina's c=0.8 and baseline)
    if all((rd / MAIN_TAGS[k] / "test.npz").exists() for k in ("baseline", 0.8)):
        s80 = pair_stats(load_tag(MAIN_TAGS["baseline"], rd), load_tag(MAIN_TAGS[0.8], rd), c=0.8)
        out["head80"] = {"baseline_conf": s80["risk_sr"], "selectivenet_g": s80["risk_sn"], "selectivenet_own_conf": s80["risk_sr_on_f"]}
    shift = rd / "shift.csv"
    worst = [r for r in rows if r["arm"] == "clean-trained" and r["kind"] == "noise" and r["method"] in ("SR", "SN")]
    if shift.exists() and worst:
        top = max(r["level"] for r in worst)
        first = [r for r in csv.DictReader(open(shift)) if r["kind"] == "noise"][-1]
        out["noise"] = {"level": top, "first_run": {"SR": float(first["cov_SR"]), "SN": float(first["cov_SN"])},
                        "second_run": {r["method"]: r["coverage"] for r in worst if r["level"] == top}}
        runs = [{"label": "first run (seed 42)", "SR": float(first["cov_SR"]), "SN": float(first["cov_SN"])}]
        for seed in sorted({r["seed"] for r in worst}):
            cov = {r["method"]: r["coverage"] for r in worst if r["level"] == top and r["seed"] == seed}
            if "SR" in cov and "SN" in cov:
                runs.append({"label": f"seed {seed}", "SR": cov["SR"], "SN": cov["SN"]})
        out["noise"]["runs"] = runs
    out["detect"] = detection(rd)
    out["labels"] = label_noise(rd)
    return out


def detection(rd):
    """Can g tell a damaged image from the same image undamaged, better than confidence? From results/damage_detection.json
    (python -m selectivenet.damage_detection). Strongest level, mean over the models of each arm."""
    f = rd / "damage_detection.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    arms = {"clean-trained": re.compile(r"^selectivenet_c0\.9_s\d+$"), "corrupted-trained": re.compile(r"^selectivenet_c0\.9_corr_s\d+$")}
    kinds = ["noise", "blur", "occlusion", "mist"]
    out = {"kinds": kinds, "arms": {}, "models": {}}
    for arm, rx in arms.items():
        tags = [t for t in d if rx.match(t)]
        out["models"][arm] = len(tags)
        out["arms"][arm] = {k: {"flag_g": float(np.mean([d[t][f"{k}/strongest"]["tpr5_g"] for t in tags])),
                                "flag_sr": float(np.mean([d[t][f"{k}/strongest"]["tpr5_sr"] for t in tags])),
                                "g_better": sum(d[t][f"{k}/{lv}"]["diff_ci"][0] > 0 for t in tags for lv in ("middle", "strongest")),
                                "n": 2 * len(tags)} for k in kinds} if tags else {}
    allc = [v for r in d.values() for v in r.values()]
    out["total"] = {"comparisons": len(allc), "g_better": sum(v["diff_ci"][0] > 0 for v in allc), "sr_better": sum(v["diff_ci"][1] < 0 for v in allc)}
    return out


def label_noise(rd):
    """Round-2 test: can g find wrongly labelled training images? From results/label_noise/{scores,summary}.json."""
    s, m = rd / "label_noise" / "scores.json", rd / "label_noise" / "summary.json"
    if not s.exists():
        return None
    sc = json.loads(s.read_text())
    out = {"share": sc["flipped_share"], "auroc": sc["auroc"], "diff": sc["g_minus_baseline_loss"], "dropped_flipped": sc["dropped_that_were_flipped"]}
    if m.exists():
        sm = json.loads(m.read_text())
        out["test_error"], out["g_minus"] = sm["test_error"], sm.get("g_minus", {})
    return out


def main(out=None, results_dir=RESULTS_DIR):
    d = build(results_dir)
    path = Path(out or ROOT / "docs" / "data" / "study.json")
    path.write_text(json.dumps(d, separators=(",", ":"), default=float))
    print(f"wrote {path}: {len(d['pairs'])} run pairs, {d['rescue']['n']} rescue conditions")
    return d


if __name__ == "__main__":
    main()
