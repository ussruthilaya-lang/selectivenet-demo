"""
Experiment 1: SelectiveNet versus the baseline at matched coverage (paper Section 4).

Reads results/ (no torch or GPU needed) and writes
    results/paper/tables/exp1_*.tex     LaTeX tables, \\input into the paper
    results/paper/figures/exp1_*.pdf    figures
and prints every number to the terminal.

    python analysis/experiment1.py                       # uses results/ in the repo
    python analysis/experiment1.py --results-dir R --out-dir O
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                    # noqa: E402
import numpy as np                                 # noqa: E402

from selectivenet import metrics, outputs          # noqa: E402
from selectivenet.config import MAIN_TAGS        # noqa: E402  the main runs (results/README.md)
from selectivenet.evaluate import _calibrated      # noqa: E402

COVERAGES = [0.7, 0.8, 0.9]
COLORS = {"baseline": "black", 0.7: "#e76f24", 0.8: "#c0392b", 0.9: "#7d3c98"}


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"  wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


def table(caption, label, header, rows, align):
    body = "\n".join("    " + " & ".join(r) + r" \\" for r in rows)
    return (f"\\begin{{table}}[t]\n  \\caption{{{caption}}}\n  \\label{{{label}}}\n  \\centering\n"
            f"  \\begin{{tabular}}{{{align}}}\n    \\toprule\n    {' & '.join(header)} \\\\\n    \\midrule\n"
            f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "paper"))
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--rerun-tag", default="baseline_reina2",
                   help="results/ folder of a second baseline trained with the same settings (optional)")
    args = p.parse_args()
    out = Path(args.out_dir)

    res = outputs.load_all(args.results_dir, main_tags=MAIN_TAGS)
    base, snets = res["baseline"], res["selectivenet"]
    missing = [c for c in COVERAGES if c not in snets] + ([] if base else ["baseline"])
    if missing:
        sys.exit(f"missing results for {missing} in {args.results_dir}")
    for name, m in [("baseline", base)] + [(f"c={c}", snets[c]) for c in COVERAGES]:
        print(f"{name:9s} trained by {m['meta'].get('trainer')}, {m['meta']['epochs']} epochs")

    B = base["test"]
    eps = metrics.hoeffding_eps(len(base["val"]["err"]))
    summary = {"hoeffding_eps": eps, "by_coverage": {}}

    # ---- main comparison --------------------------------------------------------------------
    main_rows = []
    for c in COVERAGES:
        S = snets[c]
        cov_b, r_b, a_b = _calibrated(base, "sr", c)
        cov_s, r_s, a_s = _calibrated(S, "g_logit", c)
        cov_f, r_f, _ = _calibrated(S, "sr", c)
        lo, hi = metrics.bootstrap_risk_diff(S["test"]["err"], a_s, B["err"], a_b, n_boot=args.n_boot)
        raw = float((S["test"]["g_logit"] >= 0).mean())
        summary["by_coverage"][c] = dict(
            baseline_risk=r_b, sn_risk=r_s, sn_conf_risk=r_f, diff_sn_minus_base=r_s - r_b, ci=(lo, hi),
            baseline_cov=cov_b, sn_cov=cov_s, sn_conf_cov=cov_f, sn_default_cov=raw,
            baseline_wrong=int(B["err"][a_b].sum()), baseline_answered=int(a_b.sum()),
            sn_wrong=int(S["test"]["err"][a_s].sum()), sn_answered=int(a_s.sum()))
        main_rows.append([f"{100 * c:.0f}\\%", pct(r_b), pct(r_s), f"${100 * (r_s - r_b):+.2f}$",
                          f"$[{100 * lo:+.2f}, {100 * hi:+.2f}]$"])

    write(out / "tables/exp1_main.tex", table(
        "Selective risk (\\%) at matched coverage; lower is better. Difference: SelectiveNet minus baseline "
        "in percentage points, with a 95\\% bootstrap interval.",
        "tab:exp1-main",
        ["Coverage", "Baseline", "SelectiveNet", "Difference", "95\\% interval"], main_rows, "ccccc"))
    # ---- full-coverage error and AURC ---------------------------------------------------------
    models = [("Baseline", base, "sr")] + [(f"SelectiveNet, $c = {c}$", snets[c], "g_logit") for c in COVERAGES]
    for name, m, key in models:
        t = m["test"]
        summary.setdefault("models", {})[name] = dict(full_error=float(t["err"].mean()),
                                                       aurc=float(metrics.aurc(t[key], t["err"])))
    # ---- each SelectiveNet evaluated at every target coverage (score g) ---------------------------
    summary["cross_coverage"] = {c: {e: _calibrated(snets[c], "g_logit", e)[1] for e in COVERAGES} for c in COVERAGES}
    cross_rows = [[f"SelectiveNet, trained for $c = {c}$"]
                  + [(f"\\underline{{{pct(summary['cross_coverage'][c][e])}}}" if e == c
                      else pct(summary["cross_coverage"][c][e])) for e in COVERAGES]
                  for c in COVERAGES]
    cross_rows.append(["Baseline (one model)"] + [pct(summary["by_coverage"][e]["baseline_risk"]) for e in COVERAGES])
    write(out / "tables/exp1_cross.tex", table(
        "Selective risk (\\%) of each model at each evaluated coverage (exploratory). The target $c$ is fixed "
        "in training; the evaluated coverage is set afterwards by the threshold. Underlined: the model's own "
        "target. SelectiveNets rank by $g$.",
        "tab:exp1-cross", ["Model", "Evaluated at 70\\%", "at 80\\%", "at 90\\%"], cross_rows, "lccc"))

    # ---- second baseline, same settings: a rough look at run-to-run variation ------------------------
    rerun_dir = Path(args.results_dir) / args.rerun_tag
    if (rerun_dir / "test.npz").exists():
        R = outputs.load_tag(args.rerun_tag, args.results_dir)
        risks = {c: _calibrated(R, "sr", c)[1] for c in COVERAGES}
        summary["baseline_rerun"] = dict(
            tag=args.rerun_tag, risk=risks, full_error=float(R["test"]["err"].mean()),
            aurc=float(metrics.aurc(R["test"]["sr"], R["test"]["err"])),
            max_abs_risk_diff=max(abs(risks[c] - summary["by_coverage"][c]["baseline_risk"]) for c in COVERAGES),
            same_prediction=float((R["test"]["pred"] == B["pred"]).mean()))

    # ---- figure: risk-coverage curves ------------------------------------------------------------
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3), sharey=True)
    for ax in axes:
        cv, rk = metrics.risk_coverage_curve(B["sr"], B["err"])
        ax.plot(cv, 100 * rk, color=COLORS["baseline"], lw=1.2, label="Baseline")
    for c in COVERAGES:
        t = snets[c]["test"]
        cv, rk = metrics.risk_coverage_curve(t["g_logit"], t["err"])
        axes[0].plot(cv, 100 * rk, color=COLORS[c], lw=1.2, label=f"SelectiveNet, $c={c}$")
    t = snets[0.8]["test"]
    for key, ls, lab in [("g_logit", "-", "SelectiveNet, score $g$"), ("sr", "--", "SelectiveNet, confidence of $f$")]:
        cv, rk = metrics.risk_coverage_curve(t[key], t["err"])
        axes[1].plot(cv, 100 * rk, color=COLORS[0.8], lw=1.2, ls=ls, label=lab)
    for ax, title in zip(axes, ["(a) All target coverages", "(b) Diagnostic, $c = 0.8$"]):
        ax.set_xlim(0.5, 1.0)
        ax.set_ylim(0, None)
        ax.set_xlabel("Coverage")
        ax.set_title(title, fontsize=8)
        ax.grid(alpha=0.25, lw=0.4)
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    axes[0].set_ylabel("Selective risk (%)")
    fig.tight_layout(pad=0.3)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figures/exp1_risk_coverage.pdf")
    print(f"  wrote figures/exp1_risk_coverage.pdf")

    # ---- terminal summary -------------------------------------------------------------------------
    print("\nExperiment 1 summary (percent):")
    for c, d in summary["by_coverage"].items():
        print(f"  c={c}: baseline {pct(d['baseline_risk'])} ({d['baseline_wrong']}/{d['baseline_answered']}), "
              f"SelectiveNet {pct(d['sn_risk'])} ({d['sn_wrong']}/{d['sn_answered']}), "
              f"diff {100 * d['diff_sn_minus_base']:+.2f} [{100 * d['ci'][0]:+.2f}, {100 * d['ci'][1]:+.2f}], "
              f"SN by own confidence {pct(d['sn_conf_risk'])}")
    for name, d in summary["models"].items():
        print(f"  {name:24s} full-coverage error {pct(d['full_error'])}, AURC {pct(d['aurc'])}")
    print("  SelectiveNet trained for c (rows) at matched coverage (cols 0.7/0.8/0.9): " + "; ".join(
        f"c={c}: " + "/".join(pct(r) for r in row.values()) for c, row in summary["cross_coverage"].items()))
    if "baseline_rerun" in summary:
        d = summary["baseline_rerun"]
        print(f"  baseline rerun ({d['tag']}): " + "/".join(pct(r, 3) for r in d["risk"].values())
              + f", max |diff| {pct(d['max_abs_risk_diff'], 3)}, full-coverage error {pct(d['full_error'])}, "
              f"AURC {pct(d['aurc'])}, same prediction {pct(d['same_prediction'], 1)}%")
    write(out / "tables/exp1_summary.json", json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
