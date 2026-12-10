"""
Experiment 2: the role of the auxiliary loss (paper Section 3.3).

SelectiveNets trained for c = 0.8 with alpha in {0.25, 0.5, 0.75, 1.0}; alpha = 1.0 removes the auxiliary loss.
alpha = 0.5 is the Experiment 1 run 'selectivenet_c0.8'. The runs are Reina's (results/README.md).

Reads results/ (no torch or GPU needed) and writes
    results/paper/tables/exp2_main.tex        selective risk at matched 80% coverage per alpha
    results/paper/tables/exp2_summary.json    every number, including exploratory diagnostics of g
and prints every number to the terminal.

    python analysis/experiment2.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                 # noqa: E402

from selectivenet import metrics, outputs          # noqa: E402
from selectivenet.config import MAIN_TAGS        # noqa: E402  the main runs (results/README.md)
from selectivenet.config import ALPHA              # noqa: E402
from selectivenet.evaluate import _calibrated      # noqa: E402

C = 0.8                         # target coverage of every run in Experiment 2
ALPHAS = [0.25, 0.5, 0.75, 1.0]
EVAL = [0.7, 0.8, 0.9]          # coverages also evaluated (summary only)


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def signed(x, d=2):
    return f"{round(100 * x, d) + 0.0:+.{d}f}"     # + 0.0 turns -0.0 into 0.0


def ranks(x):
    return np.argsort(np.argsort(x)).astype(float)


def error_auroc(score, err):
    """Probability that a wrong prediction gets a lower score than a correct one (ties ignored)."""
    r, n1 = ranks(-score), err.sum()
    return float((r[err].sum() - n1 * (n1 - 1) / 2) / (n1 * (len(err) - n1)))


def diagnostics(m):
    """Exploratory: how g relates to the confidence of f, and f's loss weighted by g, test vs last training epoch."""
    t = m["test"]
    err = t["err"].astype(bool)
    ce = -np.log(np.clip(t["probs"][np.arange(len(t["y"])), t["y"]], 1e-12, 1.0))
    return dict(auroc_g=error_auroc(t["g_logit"], err), auroc_conf=error_auroc(t["sr"], err),
                rank_corr_g_conf=float(np.corrcoef(ranks(t["g_logit"]), ranks(t["sr"]))[0, 1]),
                sel_loss_test=float((t["g"] * ce).sum() / t["g"].sum()),
                sel_loss_train_last_epoch=float(m["history"][-1]["sel_risk"]))


def cell(value, d, key):
    """Value (%), then its difference to alpha = 0.5 with * if the 95% interval excludes zero."""
    if key not in d:
        return f"{pct(value)} (ref.)"
    lo, hi = d[key + "_ci"]
    star = "$^{*}$" if lo > 0 or hi < 0 else ""
    return f"{pct(value)} (${signed(d[key])}${star})"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"  wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


ALPHA_TAGS = {0.25: "selectivenet_c0.8_a0.25_reina", 0.5: "selectivenet_c0.8",
              0.75: "selectivenet_c0.8_a0.75_reina", 1.0: "selectivenet_c0.8_noaux_reina"}


def boot_risk(err, acc, n_boot, seed=0):
    """95% bootstrap interval for one selective risk; same resampling as metrics.bootstrap_risk_diff."""
    rng = np.random.RandomState(seed)
    n = len(err)
    v = []
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        v.append(err[i][acc[i]].mean())
    return tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "paper"))
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    out = Path(args.out_dir)

    rd = Path(args.results_dir)
    runs = {a: outputs.load_tag(t, rd) for a, t in ALPHA_TAGS.items() if (rd / t / "test.npz").exists()}
    base = outputs.load_all(args.results_dir, main_tags=MAIN_TAGS)["baseline"]
    missing = [a for a in ALPHAS if a not in runs] + ([] if base else ["baseline"])
    if missing:
        sys.exit(f"missing results for {missing} in {args.results_dir}")
    for a in ALPHAS:
        m = runs[a]["meta"]
        print(f"alpha={a:<4} {m['tag']:24s} trained by {m.get('trainer')}, {m['epochs']} epochs, seed {m['seed']}, "
              f"alpha in meta {m.get('alpha')}")
        if a != ALPHA and m.get("alpha") != a:
            sys.exit(f"alpha in {m['tag']}/meta.json does not match {a}")

    B = base["test"]
    _, r_base, acc_base = _calibrated(base, "sr", C)
    summary = {"coverage": C, "baseline": dict(risk=r_base, risk_ci=boot_risk(B["err"], acc_base, args.n_boot),
                                               full_error=float(B["err"].mean()),
                                               aurc=float(metrics.aurc(B["sr"], B["err"]))),
               "by_alpha": {}}

    ref = runs[ALPHA]
    _, r_ref_g, acc_ref_g = _calibrated(ref, "g_logit", C)
    _, r_ref_f, acc_ref_f = _calibrated(ref, "sr", C)
    rows = []
    for a in ALPHAS:
        m, t = runs[a], runs[a]["test"]
        cov_g, r_g, acc_g = _calibrated(m, "g_logit", C)
        cov_f, r_f, acc_f = _calibrated(m, "sr", C)
        d = dict(
            full_error=float(t["err"].mean()), aurc=float(metrics.aurc(t["g_logit"], t["err"])),
            risk_g=r_g, risk_g_ci=boot_risk(t["err"], acc_g, args.n_boot), cov_g=cov_g,
            risk_f=r_f, risk_f_ci=boot_risk(t["err"], acc_f, args.n_boot), cov_f=cov_f,
            default_cov=float((t["g_logit"] >= 0).mean()),
            g_minus_baseline=r_g - r_base,
            g_minus_baseline_ci=tuple(metrics.bootstrap_risk_diff(t["err"], acc_g, B["err"], acc_base, args.n_boot)),
            f_minus_baseline=r_f - r_base,
            f_minus_baseline_ci=tuple(metrics.bootstrap_risk_diff(t["err"], acc_f, B["err"], acc_base, args.n_boot)),
            other_coverages={e: dict(risk_g=_calibrated(m, "g_logit", e)[1], risk_f=_calibrated(m, "sr", e)[1])
                             for e in EVAL},
            train_coverage=[h["coverage"] for h in m["history"]],
            train_aux_loss=[h.get("aux_loss") for h in m["history"]],
            diagnostics=diagnostics(m))
        if a != ALPHA:
            d["g_minus_ref"] = r_g - r_ref_g
            d["g_minus_ref_ci"] = tuple(metrics.bootstrap_risk_diff(t["err"], acc_g, ref["test"]["err"], acc_ref_g, args.n_boot))
            d["f_minus_ref"] = r_f - r_ref_f
            d["f_minus_ref_ci"] = tuple(metrics.bootstrap_risk_diff(t["err"], acc_f, ref["test"]["err"], acc_ref_f, args.n_boot))
            d["full_error_minus_ref"] = d["full_error"] - float(ref["test"]["err"].mean())
            everyone = np.ones(len(t["err"]), dtype=bool)
            d["full_error_minus_ref_ci"] = tuple(metrics.bootstrap_risk_diff(t["err"], everyone, ref["test"]["err"],
                                                                             everyone, args.n_boot))
        summary["by_alpha"][a] = d
        rows.append([f"{a}", f"{1 - a:g}",
                     cell(d["full_error"], d, "full_error_minus_ref"),
                     cell(r_f, d, "f_minus_ref"),
                     cell(r_g, d, "g_minus_ref")])
    rows.append("\\midrule")
    rows.append(["\\multicolumn{2}{l}{Baseline}", pct(summary["baseline"]["full_error"]), pct(r_base), "---"])

    caption = (
        "SelectiveNet trained for $c = 0.8$ with weight $\\alpha$ on the selective loss and $1 - \\alpha$ on the "
        "auxiliary loss. \\emph{Error}: error (\\%) at full coverage. \\emph{Risk}: selective risk (\\%) at "
        "matched 80\\% coverage, ranking by the confidence of $f$ or by $g$. Parentheses: difference to "
        "$\\alpha = 0.5$ in points; $^{*}$: 95\\% interval excludes zero.")
    header = ("$\\alpha$ & $1 - \\alpha$ & \\multicolumn{2}{c}{Prediction head $f$} & Selection head $g$ \\\\\n"
              "    \\cmidrule(lr){3-4} \\cmidrule(lr){5-5}\n"
              "    & & Error & Risk, conf.\\ of $f$ & Risk, $g$")
    body = "\n".join("    " + (r if isinstance(r, str) else " & ".join(r) + r" \\") for r in rows)
    write(out / "tables/exp2_main.tex",
          f"\\begin{{table}}[t]\n  \\caption{{{caption}}}\n  \\label{{tab:exp2-main}}\n  \\centering\n"
          f"  \\begin{{tabular}}{{llccc}}\n    \\toprule\n    {header} \\\\\n    \\midrule\n"
          f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")

    # ---- terminal summary -------------------------------------------------------------------------------------
    print(f"\nExperiment 2 summary (percent, matched {100 * C:.0f}% coverage):")
    lo, hi = summary["baseline"]["risk_ci"]
    print(f"  baseline: risk {pct(r_base)} [{pct(lo)}, {pct(hi)}], full-coverage error "
          f"{pct(summary['baseline']['full_error'])}, AURC {pct(summary['baseline']['aurc'])}")
    for a, d in summary["by_alpha"].items():
        line = (f"  alpha={a:<4}: error {pct(d['full_error'])}, risk g {pct(d['risk_g'])} "
                f"[{pct(d['risk_g_ci'][0])}, {pct(d['risk_g_ci'][1])}] (cov {pct(d['cov_g'], 1)}), "
                f"risk f-conf {pct(d['risk_f'])} [{pct(d['risk_f_ci'][0])}, {pct(d['risk_f_ci'][1])}], "
                f"AURC {pct(d['aurc'])}, default cov {pct(d['default_cov'], 1)}, final train cov "
                f"{pct(d['train_coverage'][-1], 1)}\n"
                f"              g - baseline {signed(d['g_minus_baseline'])} [{signed(d['g_minus_baseline_ci'][0])}, "
                f"{signed(d['g_minus_baseline_ci'][1])}], f - baseline {signed(d['f_minus_baseline'])} "
                f"[{signed(d['f_minus_baseline_ci'][0])}, {signed(d['f_minus_baseline_ci'][1])}]")
        if a != ALPHA:
            line += (f"\n              vs alpha=0.5: g {signed(d['g_minus_ref'])} [{signed(d['g_minus_ref_ci'][0])}, "
                     f"{signed(d['g_minus_ref_ci'][1])}], f {signed(d['f_minus_ref'])} [{signed(d['f_minus_ref_ci'][0])}, "
                     f"{signed(d['f_minus_ref_ci'][1])}], error {signed(d['full_error_minus_ref'])} "
                     f"[{signed(d['full_error_minus_ref_ci'][0])}, {signed(d['full_error_minus_ref_ci'][1])}]")
        line += "\n              at 70/80/90%: g " + "/".join(pct(v["risk_g"]) for v in d["other_coverages"].values()) \
                + ", f-conf " + "/".join(pct(v["risk_f"]) for v in d["other_coverages"].values())
        x = d["diagnostics"]
        line += (f"\n              exploratory: error AUROC g {x['auroc_g']:.3f}, conf. of f {x['auroc_conf']:.3f}; "
                 f"rank corr(g, conf.) {x['rank_corr_g_conf']:.3f}; g-weighted loss of f: test "
                 f"{x['sel_loss_test']:.3f}, training (last epoch) {x['sel_loss_train_last_epoch']:.3f}")
        print(line)
    summary["baseline"]["auroc_conf"] = error_auroc(B["sr"], B["err"].astype(bool))
    print(f"  baseline error AUROC (confidence) {summary['baseline']['auroc_conf']:.3f}")
    write(out / "tables/exp2_summary.json", json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
