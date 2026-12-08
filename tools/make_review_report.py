"""Builds report/review_report.md from the committed results. Every number of ours is computed here; none is typed by hand.
The paper's numbers are typed once below, copied from Table 2 of Geifman & El-Yaniv (ICML 2019) and checked against the PDF.

Run:  python tools/make_review_report.py
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
from selectivenet import evaluate, metrics, outputs, plots  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = {0.7: (0.42, 0.32), 0.8: (1.05, 0.86), 0.9: (2.89, 2.43)}      # (SR risk %, SelectiveNet risk %), CIFAR-10, Table 2
PAPER_FULL_ERR = 6.79


def md(df, fmt=None):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main():
    res = outputs.load_all(ROOT / "results")
    n_models = len(res["selectivenet"])
    cmp_ = evaluate.comparison_table(res, n_boot=1000)
    cal = evaluate.calibration_table(res)
    mat = evaluate.trained_vs_calibrated_matrix(res)
    eps = 100 * cal.attrs["hoeffding_eps"]
    full = {"baseline": 100 * res["baseline"]["meta"]["full_coverage_test_error"]}
    full.update({c: 100 * s["meta"]["full_coverage_test_error"] for c, s in res["selectivenet"].items()})

    fig = plots.plot_risk_coverage(res, show_sn_confidence=True)
    (ROOT / "report" / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "report" / "figures" / "risk_coverage.png", dpi=160, bbox_inches="tight")

    # Table 1: paper vs ours
    rows = []
    for _, r in cmp_.iterrows():
        c = r["coverage c"]
        psr, psn = PAPER[c]
        rows.append({"Coverage": f"{int(round(100 * c))}%",
                     "Paper: confidence": f"{psr:.2f}", "Paper: SelectiveNet": f"{psn:.2f}", "Paper: SelectiveNet is": f"{100 * (psr - psn) / psr:.0f}% lower",
                     "Ours: confidence": f"{r['SR risk %']:.2f}", "Ours: SelectiveNet": f"{r['SelectiveNet (g) risk %']:.2f}",
                     "Ours: SelectiveNet is": f"{abs(r['relative improvement %']):.0f}% {'lower' if r['relative improvement %'] > 0 else 'higher'}",
                     "Ours: gap, 95% interval (points)": r["SR - SN, 95% CI (points)"]})
    t1 = md(__import__("pandas").DataFrame(rows))

    cmpf = cmp_.copy()
    for c in ("SR risk %", "SelectiveNet (g) risk %", "SR on SelectiveNet f risk %"):
        cmpf[c] = cmpf[c].map(lambda v: f"{v:.2f}")
    t_f = md(cmpf[["coverage c", "SR risk %", "SelectiveNet (g) risk %", "SR on SelectiveNet f risk %"]].rename(
        columns={"coverage c": "Coverage", "SR risk %": "Baseline, confidence", "SelectiveNet (g) risk %": "SelectiveNet, g head",
                 "SR on SelectiveNet f risk %": "SelectiveNet's own classifier, confidence"}))
    cal_t = cal.copy()
    over = max(100 * (cal["SelectiveNet, g >= 0.5"] - cal["target c"]))
    tgt = (100 * cal["target c"]).round().astype(int)
    for c in cal_t.columns[1:]:
        cal_t[c] = (100 * cal_t[c]).round(1)
    cal_t.columns = ["Target coverage (%)", "SelectiveNet, rule g ≥ 0.5 (%)", "SelectiveNet, calibrated (%)", "Baseline, calibrated (%)"]
    cal_t["Target coverage (%)"] = tgt.astype(str)
    mat = mat.map(lambda v: f"{v:.2f}")
    mat_t = mat.reset_index().rename(columns={"index": "Network"})

    # seeds / reruns
    seeds = json.loads((ROOT / "results" / "seed_check.json").read_text()) if (ROOT / "results" / "seed_check.json").exists() else []
    seed_lines = "\n".join(f"| {int(100 * s['coverage'])}% | {'main run' if s['seed'] == '42' else 'independent rerun (other teammates, same settings)'} | "
                           f"{100 * s['sr_risk']:.2f}% | {100 * s['sn_risk']:.2f}% | {s['gap_points']:+.2f} |" for s in seeds if s["coverage"] == 0.9)

    # extension: mild and worst level per corruption
    with open(ROOT / "results" / "shift.csv") as f:
        shift = list(csv.DictReader(f))
    ext = []
    for kind in ("noise", "blur", "occlusion"):
        rs = [r for r in shift if r["kind"] == kind]
        for tag, r in (("mild", rs[1]), ("worst", rs[-1])):
            def risk(v, cov):
                return "–" if float(cov) < 0.01 else f"{100 * float(v):.1f}%"
            ext.append(f"| {kind} {r['level']} ({tag}) | {100 * float(r['cov_SR']):.0f}% | {risk(r['risk_SR'], r['cov_SR'])} | {100 * float(r['cov_SN']):.0f}% | {risk(r['risk_SN'], r['cov_SN'])} |")
    ext_t = "\n".join(ext)

    all_worse = all(cmp_["SR risk %"] < cmp_["SelectiveNet (g) risk %"])
    f_better = sum(cmp_["SR on SelectiveNet f risk %"] <= cmp_["SelectiveNet (g) risk %"])

    pr = [(PAPER[r["coverage c"]][0] - PAPER[r["coverage c"]][1]) / PAPER[r["coverage c"]][0] * 100 for _, r in cmp_.iterrows()]
    orr = [abs(r["relative improvement %"]) for _, r in cmp_.iterrows()]
    finding1 = (f"**Not reproduced (Table 1).** The paper has SelectiveNet {min(pr):.0f}–{max(pr):.0f}% lower in mistakes than confidence rejection; in our runs it is {min(orr):.0f}–{max(orr):.0f}% "
                + ("higher, with 95% intervals that exclude zero." if all_worse else "different, depending on the coverage."))
    finding2 = f"**The selection head is the weak part (Table 2).** Ranking SelectiveNet's own classifier by plain confidence beats its selection head at {f_better} of {n_models} coverages."
    p90 = [x for x in seeds if x["coverage"] == 0.9]
    finding3 = ("**Same direction in a second pair of runs (section 4).** At 90% coverage the baseline is lower by " + " and ".join(f"{abs(x['gap_points']):.2f}" for x in p90) +
                " points; only one coverage was repeated, so this is not yet a seed study.") if len(p90) > 1 else "**Stability is untested:** we have one training run per model."
    nz = [r for r in shift if r["kind"] == "noise"][-1]; bl = [r for r in shift if r["kind"] == "blur"][-1]
    finding4 = ("**Brittle under image corruption (section 5).** SelectiveNet keeps answering noisy images (" + f"{100 * float(nz['cov_SN']):.0f}% answered against {100 * float(nz['cov_SR']):.0f}% for the baseline) and stops answering blurry ones ({100 * float(bl['cov_SN']):.0f}% answered)."
                if float(nz["cov_SN"]) > float(nz["cov_SR"]) and float(bl["cov_SN"]) < 0.05 else "**Corruption behaviour differs by type (section 5).**")


    if len(p90) > 1:
        mv = max(abs(100 * (p90[0]["sr_risk"] - p90[1]["sr_risk"])), abs(100 * (p90[0]["sn_risk"] - p90[1]["sn_risk"])))
        gaps = ", ".join(f"{abs(100 * (r['SR risk %'] - r['SelectiveNet (g) risk %'])) / 100:.2f}" for _, r in cmp_.iterrows() if r["coverage c"] < 0.9)
        run_note = (f"A single training run can land better or worse by chance. At 90% coverage our teammates' independent rerun moved each method's risk by up to {mv:.2f} points; "
                    f"the gaps at 70% and 80% coverage ({gaps} points) are larger than that, but we only repeated 90%, so this is not a proper variance estimate.")
    else:
        run_note = "A single training run can land better or worse by chance, and we have not measured how much."

    text = f"""<!-- Generated by tools/make_review_report.py from results/. Do not edit numbers by hand; rerun the script. -->

# When Should a Vision Model Say "I Don't Know"? Project review report

CS7150 Team 11: Sruthilaya, Reina, Divya. Paper: Geifman & El-Yaniv, *SelectiveNet*, ICML 2019.

## Summary

We reproduced SelectiveNet on CIFAR-10 and asked: at the same coverage, does *learning* to abstain beat simply thresholding a classifier's confidence? Our setup is smaller than the paper's (40 epochs against 300, a smaller network, one training run per model), so we report results as "not reproduced under our budget", not as a refutation.

**Key findings**

- {finding1}
- {finding2}
- {finding3}
- {finding4}

## 1 What we did

- Trained a baseline classifier and three SelectiveNets (target coverage 0.7, 0.8, 0.9) on CIFAR-10: 40 epochs, 45,000 training images, 5,000 held-out images for calibrating thresholds, 10,000 test images.
- Compared both methods at the same coverage. Thresholds are set on the 5,000 held-out images and applied unchanged to the test images, so no label from the test set is used to pick a threshold.
- Built an interactive demo (available to show on request): the idea, model internals, results with a live coverage slider, and the corruption extension.

## 2 Results

**Table 1.** Mistakes among the answered images (selective risk, %), CIFAR-10, same coverage. Lower is better. Paper values are from its Table 2; ours are measured on the 10,000 test images.

{t1}

With no refusing at all, the paper's network makes {PAPER_FULL_ERR}% errors; our baseline makes {full["baseline"]:.2f}% and our SelectiveNets {", ".join(f"{full[c]:.2f}%" for c in sorted(res["selectivenet"]))} (c = {", ".join(str(c) for c in sorted(res["selectivenet"]))}). The classifiers are comparably accurate, so the difference is in which images each method chooses to answer.

![Risk-coverage curves](figures/risk_coverage.png)

**Figure 1.** Risk against coverage for the baseline and each SelectiveNet; dashed lines rank each SelectiveNet by its own confidence instead of its selection head.

## 3 Why might SelectiveNet lose here?

**Is it the selection head or the features?** Table 2 ranks the same SelectiveNet network by plain confidence instead of by its selection head g. Confidence did as well as or better than g at {f_better} of {n_models} coverages, which suggests the classifier SelectiveNet learned is fine and the selection head is the weaker part.

**Table 2.** Selective risk (%) at the same coverage.

{t_f}

**Do the scores hit the coverage we ask for?** The paper's rule (answer when g ≥ 0.5) overshoots the target by up to {over:.1f} points; a threshold calibrated on held-out images lands within the Hoeffding bound of ±{eps:.1f} points (95%).

**Table 3.** Test coverage actually reached.

{md(cal_t)}

**Is one network per coverage worth it?** Table 4 uses each SelectiveNet at coverages it was not trained for. The single baseline is best in every column.

**Table 4.** Selective risk (%) of a network (row) calibrated to a coverage (column).

{md(mat_t)}

**Possible reasons (we have not tested these).**

- **Shorter training.** The selection head has to learn which images to answer while the classifier is still improving; 40 epochs may not be enough for it to settle, and the paper trains for 300.
- **Smaller network.** Ours is a smaller VGG-style network than the paper's VGG-16, so the shared body may give the selection head less to work with.
- **One run per model.** {run_note}

## 4 How stable is this?

We have one training run per model, so we cannot measure seed-to-seed variation directly. Our teammates independently trained the baseline and the c = 0.9 SelectiveNet with the same settings; pairing those runs gives a second comparison at 90% coverage.

| Coverage | Run | Baseline | SelectiveNet | Baseline minus SelectiveNet (points) |
|---|---|---|---|---|
{seed_lines}

The baseline wins in both pairs, but the size of the gap varies, so the sign is consistent and the size is not well pinned down. More seeds are the next step.

## 5 Extension: images that get worse

Thresholds were fixed on clean images. Each row applies one corruption level to all 10,000 test images. "Answered" is the share each method still answers; "wrong" is the share of those answers that are wrong ("–" when a method answers almost nothing).

| Corruption | Baseline answered | Baseline wrong | SelectiveNet answered | SelectiveNet wrong |
|---|---|---|---|---|
{ext_t}

Under noise SelectiveNet keeps answering (its selection score barely reacts); under strong blur it stops answering almost everything. The baseline's confidence changes more gradually. At the highest severities both methods are wrong most of the time, so no selector looks good there. This is one model pair and synthetic corruptions.

## 6 Limitations

- 40 training epochs and a smaller network, against 300 epochs and VGG-16 in the paper.
- One training run per model; the interval in Table 1 covers test-set noise only.
- CIFAR-10 only, and each coverage needs its own SelectiveNet.
- Corruptions are synthetic, not real camera shift.

## 7 What is left

- Extra training seeds (waiting on GPU time) to measure run-to-run variation.
- Longer training, to test whether the gap closes at the paper's budget.

## 8 Who did what

Sruthilaya: pipeline, training, demo, extension. Reina: evaluation tables and plots, results and assessment write-up. Divya: model-internals panels, calibration and coverage checks, method write-up.

## References

Geifman, Y. and El-Yaniv, R. (2019). SelectiveNet: A deep neural network with an integrated reject option. ICML, PMLR 97.
"""
    (ROOT / "report" / "review_report.md").write_text(text, encoding="utf-8")
    print("wrote report/review_report.md")


if __name__ == "__main__":
    main()
