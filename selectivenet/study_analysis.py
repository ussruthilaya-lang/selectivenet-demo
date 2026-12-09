"""
Tables for the study (numpy only, no GPU):  python -m selectivenet.study_analysis

Reads results/study/<tag>.npz (selectivenet/study.py) and writes results/study_summary.csv (one row per model x method x condition).
Everything is measured with the thresholds fixed on CLEAN validation images, as a deployed model would be.

Per row:
    coverage          share of images answered
    risk              error among the answered images
    wrong_answers     share of ALL images that were answered and wrong        (unsafe answers)
    refused_right     share of the REFUSED images the model's own prediction had right   (unnecessary abstention)
    risk_recal        risk when the threshold is re-set on the corrupted images to answer the clean-target share of them
                      (labels not used): separates "the ranking is bad" from "the threshold drifted"
Methods: SR = softmax confidence of a baseline; SN = SelectiveNet's g; SR_on_f = softmax confidence of SelectiveNet's own f;
    Rescue = SN's answers, plus images SN refused when the paired baseline is confident AND predicts the same class (the VLM-paper idea).
    Rescue row also has risk_matched_SR / risk_matched_SN: risk of SR / SN when each answers the same number of images as Rescue.
"""
import csv
import re
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR


def risk_at_coverage(score, err, c):
    """Risk of the top fraction c of images by score (stable order, ties broken by position)."""
    k = max(1, int(round(c * len(err))))
    return float(err[np.argsort(-score, kind="stable")[:k]].mean())


def rescue_accept(acc_sn, acc_base, pred_sn, pred_base):
    """SelectiveNet's answers plus refused images where the baseline is confident and agrees on the class."""
    return acc_sn | (acc_base & (pred_sn == pred_base))


def _row(accept, err, **extra):
    refused = ~accept
    return {"coverage": float(accept.mean()), "risk": float(err[accept].mean()) if accept.any() else float("nan"),
            "wrong_answers": float((accept & (err > 0)).mean()),
            "refused_right": float((err[refused] == 0).mean()) if refused.any() else float("nan"), **extra}


def load_study(study_dir):
    out = {}
    for f in sorted(Path(study_dir).glob("*.npz")):
        with np.load(f) as z:
            out[f.stem] = {k: z[k] for k in z.files}
    return out


def split_tag(tag):
    """'selectivenet_c0.9_corr_s1' -> ('selectivenet', '_corr_s1');  'baseline' -> ('baseline', '')."""
    for stem in ("baseline", "selectivenet_c0.9", "selectivenet_c0.8", "selectivenet_c0.7"):
        if tag == stem or tag.startswith(stem + "_"):
            return stem, tag[len(stem):]
    return tag, ""


def analyse(study):
    rows = []
    for tag, d in study.items():
        stem, suffix = split_tag(tag)
        arm = ("corrupted-trained" if "_corr" in suffix else "no-helper" if "_noaux" in suffix
               else "helper-weight" if re.search(r"_a\d", suffix) else "long-trained" if re.search(r"_ep\d+", suffix) else "clean-trained")
        m = re.search(r"_s(\d+)$", suffix)
        seed = m.group(1) if m else "42"
        c = float(d["coverage"])
        err_all = (d["pred"] != d["y"][None]).astype(float)
        methods = [("SR", d["sr"], d["tau_sr"])] if stem == "baseline" else [("SN", d["g_logit"], d["tau_g"]), ("SR_on_f", d["sr"], d["tau_sr"])]
        for name, score, tau in methods:
            for ci in range(len(d["kinds"])):
                err = err_all[ci]
                rows.append({"model": tag, "arm": arm, "seed": seed, "method": name, "kind": str(d["kinds"][ci]), "level": float(d["levels"][ci]),
                             **_row(score[ci] >= tau, err), "risk_recal": risk_at_coverage(score[ci], err, c)})
        base = study.get("baseline" + suffix)
        if stem.startswith("selectivenet") and base is not None:
            for ci in range(len(d["kinds"])):
                err = err_all[ci]
                acc = rescue_accept(d["g_logit"][ci] >= d["tau_g"], base["sr"][ci] >= base["tau_sr"], d["pred"][ci], base["pred"][ci])
                be = (base["pred"][ci] != d["y"]).astype(float)
                rows.append({"model": tag, "arm": arm, "seed": seed, "method": "Rescue", "kind": str(d["kinds"][ci]), "level": float(d["levels"][ci]),
                             **_row(acc, err), "risk_recal": float("nan"),
                             "risk_matched_SR": risk_at_coverage(base["sr"][ci], be, acc.mean()),
                             "risk_matched_SN": risk_at_coverage(d["g_logit"][ci], err, acc.mean())})
    return rows


def write_csv(rows, path):
    cols = ["model", "arm", "seed", "method", "kind", "level", "coverage", "risk", "wrong_answers", "refused_right", "risk_recal",
            "risk_matched_SR", "risk_matched_SN"]
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def summary(rows, kinds=("noise", "blur", "occlusion", "mist"), measures=("coverage", "risk", "wrong_answers", "refused_right")):
    """Mean over the non-zero severities and over seeds, per (arm, method, kind); plus the clean row. Returns list of dict."""
    out, keys = [], sorted({(r["arm"], r["method"]) for r in rows})
    for arm, method in keys:
        for kind in ("clean",) + tuple(kinds):
            sel = [r for r in rows if r["arm"] == arm and r["method"] == method and r["kind"] == kind and (kind == "clean" or r["level"] > 0)]
            if sel:
                out.append({"arm": arm, "method": method, "kind": kind, "n_runs": len({r["model"] for r in sel}),
                            **{m: float(np.nanmean([r[m] for r in sel])) if not all(np.isnan(r[m]) for r in sel) else float("nan") for m in measures}})
    return out


def print_summary(rows):
    print(f"{'arm':18}{'method':9}{'kind':11}{'runs':>5}{'answered':>10}{'risk':>8}{'wrong ans':>11}{'refused-but-right':>19}")
    for r in summary(rows):
        print(f"{r['arm']:18}{r['method']:9}{r['kind']:11}{r['n_runs']:>5}{100*r['coverage']:>9.1f}%{100*r['risk']:>7.1f}%"
              f"{100*r['wrong_answers']:>10.1f}%{100*r['refused_right']:>18.1f}%")


def clean_table(rows):
    """Clean images only, thresholds at the 90% target: error among answered, per arm and method. The headline SR-vs-SelectiveNet comparison."""
    print("\nClean images, error among answered (target coverage 90%):")
    print(f"{'arm':18}{'model':34}{'method':9}{'answered':>10}{'risk':>8}")
    for r in rows:
        if r["kind"] == "clean":
            print(f"{r['arm']:18}{r['model']:34}{r['method']:9}{100*r['coverage']:>9.1f}%{100*r['risk']:>7.2f}%")


def main(study_dir=None, out=None):
    study = load_study(study_dir or RESULTS_DIR / "study")
    if not study:
        raise SystemExit("no results/study/*.npz found; run python -m selectivenet.study first")
    rows = analyse(study)
    write_csv(rows, out or RESULTS_DIR / "study_summary.csv")
    print_summary(rows)
    clean_table(rows)


if __name__ == "__main__":
    main()
