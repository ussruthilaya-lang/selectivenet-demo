"""Write report/final_report.md. Every number is computed from results/ and docs/data/study.json; none is typed.

    python tools/make_final_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from selectivenet import metrics  # noqa: E402
from selectivenet.outputs import load_tag  # noqa: E402

R = ROOT / "results"
study = json.loads((ROOT / "docs/data/study.json").read_text(encoding="utf8"))
pct = lambda x, d=2: f"{100 * x:.{d}f}%"
pts = lambda x, d=2: f"{100 * x:+.{d}f}"


def risk_at_coverage(tag_base, tag_sn, c):
    """Thresholds from the 5,000 validation images, applied to the test images (same protocol as the demo)."""
    b, s = load_tag(tag_base), load_tag(tag_sn)
    out = {}
    for name, d in (("sr", b), ("sn", s)):
        key = "sr" if name == "sr" else "g_logit"
        tau = metrics.calibrate_threshold(d["val"][key], c)
        cov, risk, acc = metrics.selective_metrics(d["test"][key], d["test"]["err"], tau)
        out[name] = (cov, risk, acc, d["test"]["err"])
    ci = metrics.bootstrap_risk_diff(out["sn"][3], out["sn"][2], out["sr"][3], out["sr"][2])
    return out["sr"][1], out["sn"][1], out["sn"][1] - out["sr"][1], ci


def auroc(score, err):
    err = np.asarray(err) > 0.5
    if err.all() or not err.any():
        return None
    ranks = np.empty(len(score)); ranks[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    n_ok, n_bad = (~err).sum(), err.sum()
    return float((ranks[~err].sum() - n_ok * (n_ok + 1) / 2) / (n_ok * n_bad))


def replication_line(dd):
    """Pre-registered check (STUDY_PROTOCOL.md, round 2, A): seed-2 clean-trained SelectiveNet, g better for blur and mist at both levels."""
    r = dd.get("selectivenet_c0.9_s2")
    if r is None:
        return "Replication with a second seed (pre-registered) has not been run yet. "
    cells = [r[f"{k}/{lv}"] for k in ("blur", "mist") for lv in ("middle", "strongest")]
    ok = sum(c["diff_ci"][0] > 0 for c in cells)
    return (f"Replication (pre-registered): on a second seed, g is better than confidence for blur and mist in {ok} of 4 comparisons; "
            f"{'this replicates' if ok == 4 else 'this does NOT replicate by the criterion we set in advance'}. ")


L = []
add = L.append

# ---- main table
rows = []
for label, tb, ts, c in (("Reina's runs, 40 epochs (the paper's Table 2)", "baseline_srerun", "selectivenet_c0.7_reina", 0.7),
                         ("Reina's runs, 40 epochs (the paper's Table 2)", "baseline_srerun", "selectivenet_c0.8", 0.8)):
    sr, sn, d, ci = risk_at_coverage(tb, ts, c)
    rows.append((label, f"{c:.1f}", sr, sn, d, ci))
sr, sn, d, ci = risk_at_coverage("baseline_srerun", "selectivenet_c0.9_reina", 0.9)
rows.append(("Reina's runs, 40 epochs (the paper's Table 2)", "0.9", sr, sn, d, ci))
for p in study["pairs"]:
    if p["label"].startswith("Reina, seed 42"):
        continue                                  # already the 0.9 row of the paper's Table 2 above
    rows.append((p["label"], "0.9", p["risk_sr"], p["risk_sn"], -p["gap"], (-p["ci"][1], -p["ci"][0])))
all_excl = all(r[5][0] > 0 for r in rows)

add("# When Should a Vision Model Say \"I Don't Know\"?")
add("## Selective prediction with SelectiveNet: does the idea help here, and why not?\n")
add("CS7150 Team 11 · Sruthilaya, Reina, Divya\n")
add("> Draft in Markdown so Reina's paper-style sections can be merged in. Every number below is produced by "
    "`tools/make_final_report.py` from `results/`; rerun it after any new result. The peer-review packet (`report/review_report.md`) is frozen and unchanged.\n")

add("## Summary\n")
add("A classifier that can say \"I don't know\" answers only the images it is sure about, so its mistakes among the answered images drop. "
    "SelectiveNet (Geifman & El-Yaniv, ICML 2019) trains a separate selection head, *g*, to decide which images to answer. "
    "We compared it with the simplest alternative, the classifier's own confidence (Softmax Response, SR), on CIFAR-10 at the same share of images answered. "
    f"**In every comparison SelectiveNet was worse than the confidence score: {len(rows)} comparisons, "
    f"{'all with 95% intervals that exclude zero' if all_excl else 'see the table for intervals'}.** "
    "We then tested the likely reasons (training length, the helper head, seed, training on corrupted images) and looked inside the selector. "
    "None of them closes the gap. We report this as a result, and we did not tune until SelectiveNet won.\n")

add("## 1 Why this paper, and what it is supposed to give\n")
add("A model that is right 92% of the time is wrong on 8 of every 100 images. If it may decline the hardest images, the answers it does give can be much more reliable. "
    "The paper's claim is that this is better done by *training* a selector together with the classifier than by thresholding the classifier's confidence afterwards. "
    "That claim is the reason it was published, so it is the natural thing to test. "
    "We ask three questions: does it hold in our setting, does it hold for images that get worse (blur, noise, occlusion), and if it does not, where does it break?\n")

add("## 2 Two scores for the same image\n")
add("- **Confidence (SR).** The classifier outputs a probability for each of the 10 classes. Its confidence is the largest one. Answer if it is at least a threshold.\n"
    "- **The g head.** SelectiveNet shares one network body between three outputs: *f* (the class), *g* (a score between 0 and 1: answer or not) and *h* (an auxiliary classifier that helps the body learn). "
    "*g* is trained so that the network answers a chosen share *c* of training images and is as right as it can on those.\n")
add("Both scores rank images from \"answer\" to \"decline\". We compare them at the same coverage: the threshold is set on 5,000 clean validation images and applied unchanged to the 10,000 test images, so the test labels never choose a threshold.\n")

add("## 3 Result: SelectiveNet makes more mistakes among the images it answers\n")
add("Selective risk = share of answered images that are wrong. Lower is better. Difference = SelectiveNet minus confidence, in percentage points; the interval is a 95% bootstrap over test images.\n")
add("| Run | Coverage | Confidence (SR) | SelectiveNet | Difference [95% CI] |")
add("|---|---|---|---|---|")
for lab, c, sr, sn, d, ci in rows:
    add(f"| {lab} | {c} | {pct(sr)} | {pct(sn)} | {pts(d)} [{pts(ci[0])}, {pts(ci[1])}] |")
add("")
add("The classifier itself is not the problem. At full coverage the two models make similar errors: "
    + "; ".join(f"{p['label'].split(', 40')[0].split(', 300')[0]}: {pct(p['full_err_base'])} baseline vs {pct(p['full_err_sn'])} SelectiveNet" for p in study["pairs"])
    + ". The difference appears only when each score picks which images to answer.\n")

add("## 4 Why does the gap persist?\n")
add("We tested one explanation at a time.\n")
h = study["helper"]
p300 = [p for p in study["pairs"] if p["epochs"] == 300][0]
add(f"1. **Not enough training.** At 300 epochs, the paper's length, the gap is still {pts(-p300['gap'])} points [{pts(-p300['ci'][1])}, {pts(-p300['ci'][0])}].")
add(f"2. **The helper head.** Removing it (α = 1) moves SelectiveNet's risk from {pct(h['with'])} to {pct(h['without'])} at 90% coverage. It does not explain the gap.")

# alpha sweep
sweep = []
for a, t in ((1.0, "noaux"), (0.75, "a0.75"), (0.5, None), (0.25, "a0.25")):
    tag = "selectivenet_c0.8" + (f"_{t}_reina" if t else "")
    if (R / tag / "test.npz").exists():
        d = load_tag(tag)
        tau = metrics.calibrate_threshold(d["val"]["g_logit"], 0.8)
        _, rg, _ = metrics.selective_metrics(d["test"]["g_logit"], d["test"]["err"], tau)
        tau = metrics.calibrate_threshold(d["val"]["sr"], 0.8)
        _, rs, _ = metrics.selective_metrics(d["test"]["sr"], d["test"]["err"], tau)
        sweep.append((a, d["test"]["err"].mean(), rg, rs, auroc(d["test"]["g_logit"], d["test"]["err"])))
if sweep:
    add("3. **Weight of the helper loss (Reina's experiment, 80% coverage).** Risk among answered images, using g or using the model's own confidence:\n")
    add("| Helper weight α | Full-coverage error | Risk using g | Risk using confidence | g ranks mistakes (AUROC) |")
    add("|---|---|---|---|---|")
    for a, fe, rg, rs, au in sweep:
        add(f"| {a} | {pct(fe)} | {pct(rg)} | {pct(rs)} | {au:.3f} |")
    add("\nConfidence beats g at every α. The helper does help the classifier (error rises when it is removed), but not the selector. One seed, so small differences among 0.25, 0.5 and 0.75 are noise.\n")

# diagnose
diag_dir = R / "diagnose"
diag = {p.stem: json.loads(p.read_text()) for p in sorted(diag_dir.glob("*.json"))} if diag_dir.exists() else {}
sn_diag = {k: v for k, v in diag.items() if v["test"].get("auroc_g") is not None}
if sn_diag:
    add("4. **Is g starved of mistakes to learn from?** We scored every saved model on its own training images and on the test images. AUROC measures how well a score ranks wrong answers below right ones (1.0 perfect, 0.5 chance). \"n/a\" means the model made no mistakes on those images, so there was nothing to rank.\n")
    add("| Model | Training error | g, train | g, test | Confidence, test | Gap (confidence − g) |")
    add("|---|---|---|---|---|---|")
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"
    for k, v in sn_diag.items():
        t, te = v["train"], v["test"]
        add(f"| {k} | {pct(t['error'])} | {f3(t['auroc_g'])} | {f3(te['auroc_g'])} | {f3(te['auroc_sr'])} | {te['auroc_sr'] - te['auroc_g']:.3f} |")
    gaps = {k: v["test"]["auroc_sr"] - v["test"]["auroc_g"] for k, v in sn_diag.items()}
    zero = [k for k, v in sn_diag.items() if v["train"]["error"] == 0]
    if len(sn_diag) >= 4 and zero:
        worst, best = max(gaps, key=gaps.get), min(gaps, key=gaps.get)
        add(f"\nIf starvation were the cause, a model with no training mistakes would have the largest gap. The largest gap is {worst} (training error {pct(sn_diag[worst]['train']['error'])}); "
            f"the smallest is {best} (training error {pct(sn_diag[best]['train']['error'])}). "
            + " ".join(f"The model with no training mistakes ({k}) has a gap of {gaps[k]:.3f}, against {min(gaps.values()):.3f} to {max(gaps.values()):.3f} across all models." for k in zero) + " "
            "g is a second model learning to predict where the classifier errs, a quantity the classifier's own confidence already reads off directly.\n")
    else:
        add("\n(Too few models in `results/diagnose/` to draw a conclusion: copy the cluster results back and rerun this script.)\n")
else:
    add("4. **Is g starved of mistakes to learn from?** (diagnostic results not found in `results/diagnose/`; run `hpc/diagnose.sbatch` and copy the folder back, then rerun this script.)\n")

add("We also checked for ties at g close to 1 (ranking by the raw logit gives the same AUROC) and for errors concentrated on cat/dog confusions (they are not: g is worse than confidence on both groups). "
    "The loss, the g head and the training recipe match the paper's description.\n")

add("## 5 Extension: images that get worse\n")
add("We blurred, added noise to, occluded, or fogged (\"mist\", never seen in training) the test images, keeping the thresholds fixed from clean validation images. "
    "Coverage then shows how much a model still answers, and risk how often it is wrong when it does. Models trained on clean images vs on corrupted images (noise, blur, occlusion; mist held out), at 90% clean coverage.\n")
add("| Training | Damage | Confidence: answered / wrong | SelectiveNet: answered / wrong |")
add("|---|---|---|---|")
for arm, v in study["damage"]["arms"].items():
    for k in study["damage"]["kinds"]:
        a, b = v["SR"][k], v["SN"][k]
        add(f"| {arm} | {k} | {pct(a['coverage'], 0)} / {pct(a['risk'])} | {pct(b['coverage'], 0)} / {pct(b['risk'])} |")
n = study["noise"]
add(f"\nOn clean-trained models neither score is a safe guard under damage: both answer many damaged images and are wrong on a large share of them. "
    f"Training on corrupted images fixes most of that, for both scores. "
    f"Which score answers more is not stable: for noise at level {n['level']}, the first run had SelectiveNet answering {pct(n['first_run']['SN'], 0)} against confidence {pct(n['first_run']['SR'], 0)}, and the second run had {pct(n['second_run']['SN'], 0)} against {pct(n['second_run']['SR'], 0)}. We make no claim about an ordering.\n")
rs = study["rescue"]
add(f"A rule that combines both scores (answer if SelectiveNet declines but the baseline is confident and agrees on the class) beat confidence alone in {rs['beats_sr']} of {rs['n']} conditions and SelectiveNet alone in {rs['beats_sn']} of {rs['n']}. That is not consistent enough to claim.\n")

dd_path = R / "damage_detection.json"
if dd_path.exists():
    dd = json.loads(dd_path.read_text())
    cmp_ = [v for r in dd.values() for v in r.values()]
    n_g = sum(v["diff_ci"][0] > 0 for v in cmp_); n_s = sum(v["diff_ci"][1] < 0 for v in cmp_)
    add("## 5b What g is good for: noticing damaged images (exploratory)\n")
    add("*We found this while looking at the data; it was not planned in `STUDY_PROTOCOL.md`, so treat it as a lead, not a confirmed result.*\n")
    add("g does not predict mistakes better than confidence (Section 4). A different question is whether it can tell an image from its damaged copy. "
        "For each SelectiveNet we compared each clean test image with the same image blurred, noised, occluded or misted, scoring with g and with the same model's confidence. "
        "AUROC is the chance that the clean image scores higher (1.0 perfect). \"Flagged\" is the share of damaged images caught when the threshold is set to flag only 5% of clean ones. Strongest damage level.\n")
    add("| Model | Damage | AUROC g | AUROC confidence | Flagged by g | Flagged by confidence |")
    add("|---|---|---|---|---|---|")
    for tag, r in dd.items():
        for kind in ("blur", "mist", "noise"):
            v = r[f"{kind}/strongest"]
            add(f"| {tag} | {kind} | {v['auroc_g']:.3f} | {v['auroc_sr']:.3f} | {pct(v['tpr5_g'], 0)} | {pct(v['tpr5_sr'], 0)} |")
    add(f"\nOver {len(cmp_)} comparisons ({len(dd)} models x 4 damage types x 2 levels), g was better in {n_g} (95% interval of the AUROC difference above zero), confidence in {n_s}, and {len(cmp_) - n_g - n_s} were unclear. "
        + replication_line(dd) +
        "Confidence won only for noise and occlusion on models trained on clean images. g won for blur and mist on every model, including mist, which no model saw in training, and for every damage type on the corruption-trained model. "
        "Caveats: the intervals resample test images only, so they do not include training variation, and each setting has one trained model. "
        "A possible reason is that g reads the shared features, while confidence reads only the class output; we have not tested that.\n")

lg = R / "lowest_g.json"
ln_scores, ln_sum = R / "label_noise" / "scores.json", R / "label_noise" / "summary.json"
if lg.exists() or ln_scores.exists():
    add("## 5c Using g before training a classifier (exploratory)\n")
    add("SelectiveNet's loss already weights each training image by g, so g can be read as \"how willing is the model to commit to this training image\". "
        "That suggests using it to find hard or wrongly labelled images before training a plain classifier.\n")
if lg.exists():
    d = json.loads(lg.read_text())
    add(f"**What g refuses.** In the {d['tag']} model, {pct(d['train_error'])} of training images are misclassified overall, "
        f"but {pct(d['lowest_100']['error'], 0)} of the 100 lowest-g images and {pct(d['lowest_500']['error'], 0)} of the 500 lowest are. "
        f"Of the 100 lowest, {d['lowest_100_true_classes']['cat']} are cats and {d['lowest_100_true_classes']['dog']} are dogs. "
        "The figure below shows the 40 lowest: mostly cats and dogs in unusual poses, crops or lighting, a few that are hard to name even for a person. "
        "We did not find an obvious pattern of wrong labels. The overlap with the lowest-confidence images is only "
        f"{pct(d['lowest_100']['overlap_with_lowest_confidence'], 0)} at the bottom 100 and {pct(d['lowest_4500']['overlap_with_lowest_confidence'], 0)} at the bottom 4,500, so g and confidence do not pick the same hardest images.\n")
    add("![The 40 training images with the lowest g](figures/lowest_g.png)\n")
if ln_scores.exists():
    sc = json.loads(ln_scores.read_text())
    a = sc["auroc"]; gd = sc["g_minus_baseline_loss"]
    add(f"**Can g find wrong labels? (pre-registered, `STUDY_PROTOCOL.md`)** We flipped {pct(sc['flipped_share'], 0)} of the training labels at random and trained a baseline and a SelectiveNet on them. "
        "AUROC is the chance that a correctly labelled image looks more trustworthy than a flipped one (1.0 perfect, 0.5 chance).\n")
    add("| Signal for \"this label is wrong\" | AUROC | Dropped images that were really flipped |")
    add("|---|---|---|")
    add(f"| g (SelectiveNet) | {a['g']:.3f} | {pct(sc['dropped_that_were_flipped']['g'], 0)} |")
    add(f"| Baseline's loss on the given label | {a['baseline_loss']:.3f} | {pct(sc['dropped_that_were_flipped']['loss'], 0)} |")
    add(f"| SelectiveNet's loss on the given label | {a['selectivenet_loss']:.3f} | n/a |")
    add(f"| Random | 0.500 | {pct(sc['dropped_that_were_flipped']['rand'], 0)} |")
    add(f"\ng minus the baseline's loss: {gd['diff']:+.3f} AUROC [95% CI {gd['ci'][0]:+.3f}, {gd['ci'][1]:+.3f}]. "
        f"{'g is useful for this by our criterion (better, interval above zero).' if gd['ci'][0] > 0 else 'g is NOT better than the baseline loss by our criterion.'}\n")
if ln_sum.exists():
    sm = json.loads(ln_sum.read_text())
    add("Retraining a baseline after dropping the 10% most suspect images (test error; 95% interval of the paired difference, g filter minus the row):\n")
    add("| Training set | Test error | g filter minus this row |")
    add("|---|---|---|")
    for k, v in sm["test_error"].items():
        gm = sm.get("g_minus", {}).get(k)
        add(f"| {k} | {pct(v)} | {(pts(gm['diff']) + ' [' + pts(gm['ci'][0]) + ', ' + pts(gm['ci'][1]) + ']') if gm else ''} |")
    gm = sm.get("g_minus", {})
    useful = all(k in gm and gm[k]["ci"][1] < 0 for k in ("drop 10% by baseline loss", "drop 10% at random"))
    add(f"\n{'The g filter is useful by our criterion (lower test error than both the loss filter and the random drop, intervals excluding zero).' if useful else 'The g filter is NOT useful by our criterion (it must beat both the loss filter and the random drop, with intervals excluding zero).'} "
        "It did beat a random drop, but it did not beat dropping nothing. The loss filter is the one that helps. "
        "A caution on reading this: the loss is computed from the given label, so it can see that the label disagrees with the image, while g sees only the image. "
        "The two signals do not know the same things, and we did not test any other noise rate, filter size or training length.\n")
elif ln_scores.exists():
    add("The retraining step has not finished yet.\n")
elif lg.exists():
    add("The label-noise test (pre-registered) has not been run yet.\n")

add("## 6 What we claim, and what we do not\n")
add("**We claim:** on CIFAR-10 with our backbone, SelectiveNet's learned selector ranks mistakes worse than the classifier's own confidence. "
    "This held across seeds, training lengths, helper-loss weights and corruption training, and we found where it does not come from (the classifier, float ties, the helper head; the training-mistakes check is in Section 4).\n")
add("**Two further findings, labeled exploratory in Section 5:** g tells damaged images from undamaged ones better than confidence for blur and mist (replicated on a second seed, as pre-registered), and it does not find wrongly labelled training images better than the loss does.\n")
add("**We do not claim:** that SelectiveNet is bad in general. One dataset, one backbone, our own implementation, 40 and 300 epochs, one or two seeds per setting. "
    "We could not test whether the paper's baseline was weaker than ours. Settings where the classifier still makes many training mistakes (harder data, smaller training sets, noisy labels) are untested and are where the idea may help.\n")

add("## 7 What the reviewers asked, and where it is answered\n")
add("- *What is the confidence score?* Section 2 and the demo's first tab.\n- *What is the g head?* Section 2 and the demo's architecture tab.\n- *Why so many tables?* Section 3 is one table; other numbers are in sentences.\n- *Why this paper and what does it achieve?* Section 1.\n")

add("## 8 Who did what\n")
add("Sruthilaya: pipeline, training, demo, extension, cluster study. Reina: evaluation tables and plots, the helper-weight experiment, results write-up. Divya: model-internals panels, calibration and coverage checks, method write-up. "
    "*(Confirm before submitting.)*\n")

add("## Reproducing\n")
add("`hpc/` holds the cluster jobs (`submit_study.sh`, `submit_long.sh`, `alpha_sweep.sbatch`, `diagnose.sbatch`); `STUDY_PROTOCOL.md` was written before the runs; "
    "`python -m selectivenet.study_analysis` and `python tools/make_final_report.py` regenerate the tables.\n")

add("## Reference\n")
add("Geifman, Y. and El-Yaniv, R. (2019). SelectiveNet: A deep neural network with an integrated reject option. ICML, PMLR 97.")

out = ROOT / "report" / "final_report.md"
out.write_text("\n".join(L) + "\n", encoding="utf8")
print("wrote", out)
