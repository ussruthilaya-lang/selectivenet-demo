"""
Analysis: what do the models abstain on? (paper Section 4.3, "Analysis")

Compares the images each method rejects with how hard they are for humans, using CIFAR-10H
(Peterson et al., 2019): about 51 human labels per CIFAR-10 test image.

Needs, in data/ (git-ignored, public files):
    data/cifar10h/cifar10h-counts.npy        https://github.com/jcpeterson/cifar-10h (data/)
    data/cifar-10-batches-bin/test_batch.bin https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz

Reads results/ (no torch or GPU needed) and writes
    results/paper/tables/abstain_gap.tex       human-agreement gap Delta per method and coverage
    results/paper/tables/abstain_class.tex     rejection rate per class at c = 0.8
    results/paper/tables/abstain_summary.json  every number
    results/paper/figures/abstain_examples.pdf the 8 highest- and 8 lowest-scored test images per method at c = 0.8

    python analysis/analysis_abstain.py
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np                                 # noqa: E402

from selectivenet import outputs                   # noqa: E402
from selectivenet.config import MAIN_TAGS        # noqa: E402  the main runs (results/README.md)
from selectivenet.evaluate import _calibrated      # noqa: E402

COVERAGES = [0.7, 0.8, 0.9]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
SHORT = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
N_EXAMPLES = 8
AMBIGUOUS = 0.5           # a(x) below this: fewer than half of the annotators chose the official label


def two(top, bottom):
    """A two-line table header cell."""
    return f"\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{top}\\\\{bottom}\\end{{tabular}}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def signed(x):
    return f"{round(100 * x, 1) + 0.0:+.1f}"          # + 0.0 turns -0.0 into 0.0


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"  wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


def table(caption, label, header, rows, align):
    body = "\n".join("    " + (r if isinstance(r, str) else " & ".join(r) + r" \\") for r in rows)
    return (f"\\begin{{table}}[t]\n  \\caption{{{caption}}}\n  \\label{{{label}}}\n  \\centering\n"
            f"  \\begin{{tabular}}{{{align}}}\n    \\toprule\n    {' & '.join(header)} \\\\\n    \\midrule\n"
            f"{body}\n    \\bottomrule\n  \\end{{tabular}}\n\\end{{table}}\n")


def error_auroc(score, err):
    """Probability that a wrong prediction gets a lower score than a correct one (ties count half)."""
    order = np.argsort(score, kind="mergesort")
    r = np.empty(len(score))
    r[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):                       # average ranks over ties
        t = score == v
        if t.sum() > 1:
            r[t] = r[t].mean()
    n1, n0 = err.sum(), (~err).sum()
    return float(1 - (r[err].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load_cifar10_test(path):
    """CIFAR-10 binary format: 10,000 records of 1 label byte + 3,072 pixel bytes (R, G, B planes)."""
    raw = np.fromfile(path, dtype=np.uint8).reshape(10000, 3073)
    return raw[:, 0].astype(int), raw[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)


def gap(a, answered, w=None):
    """Delta = mean human agreement on answered images - on rejected images (w: bootstrap counts)."""
    w = np.ones_like(a) if w is None else w
    return (w * a * answered).sum() / (w * answered).sum() - (w * a * ~answered).sum() / (w * ~answered).sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--out-dir", default=str(ROOT / "results" / "paper"))
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    out, data = Path(args.out_dir), Path(args.data_dir)

    # ---- data: human agreement a(x) and the test labels -------------------------------------------
    counts = np.load(data / "cifar10h/cifar10h-counts.npy", allow_pickle=False)
    labels, images = load_cifar10_test(data / "cifar-10-batches-bin/test_batch.bin")
    res = outputs.load_all(args.results_dir, main_tags=MAIN_TAGS)
    base, snets = res["baseline"], res["selectivenet"]
    if base is None:
        sys.exit(f"missing baseline results in {args.results_dir}")
    y = base["test"]["y"]
    if not np.array_equal(y, labels):
        sys.exit("test labels in results/ do not match the CIFAR-10 test file order")
    n_ann = counts.sum(1)
    a = counts[np.arange(len(y)), y] / n_ann
    ambiguous = a < AMBIGUOUS
    print(f"CIFAR-10H: {n_ann.min()}-{n_ann.max()} labels per image (mean {n_ann.mean():.1f}); "
          f"mean agreement {pct(a.mean())}%; all annotators agree on {pct((a == 1).mean())}%; "
          f"ambiguous (a < {AMBIGUOUS}): {ambiguous.sum()} images")

    coverages = [c for c in COVERAGES if c in snets]
    missing = [c for c in COVERAGES if c not in snets]
    if missing:
        print(f"NOTE: SelectiveNet results missing for c = {missing}; tables cover c = {coverages} only")
    if not coverages:
        sys.exit("no SelectiveNet results found")

    rng = np.random.default_rng(0)
    W = [np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)) for _ in range(args.n_boot)]
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

    summary = {"n_annotators": [int(n_ann.min()), int(n_ann.max()), float(n_ann.mean())],
               "mean_agreement": float(a.mean()), "n_ambiguous": int(ambiguous.sum()), "by_coverage": {}}
    rows, masks = [], {}
    for c in coverages:
        _, _, ans_b = _calibrated(base, "sr", c)
        _, _, ans_s = _calibrated(snets[c], "g_logit", c)
        _, _, ans_f = _calibrated(snets[c], "sr", c)       # diagnostic: SelectiveNet ranked by the confidence of f
        masks[c] = {"Baseline": ans_b, "SelectiveNet": ans_s, "SelectiveNet_fconf": ans_f}
        boot_b = np.array([gap(a, ans_b, w) for w in W])
        boot_s = np.array([gap(a, ans_s, w) for w in W])
        d = {}
        for name, ans, boot in [("Baseline", ans_b, boot_b), ("SelectiveNet", ans_s, boot_s)]:
            d[name] = dict(coverage=float(ans.mean()), a_answered=float(a[ans].mean()),
                           a_rejected=float(a[~ans].mean()), gap=float(gap(a, ans)), gap_ci=ci(boot),
                           ambiguous_rejected=float((~ans)[ambiguous].mean()),
                           ambiguous_rejected_n=int((~ans)[ambiguous].sum()))
        d["diff_sn_minus_base"] = dict(gap=d["SelectiveNet"]["gap"] - d["Baseline"]["gap"], ci=ci(boot_s - boot_b))

        # exploratory: the answered errors, and the images on which g and the confidence of f disagree
        err_b, err_s = base["test"]["err"].astype(bool), snets[c]["test"]["err"].astype(bool)
        ex = {}
        for name, ans, err in [("Baseline", ans_b, err_b), ("SelectiveNet", ans_s, err_s),
                               ("SelectiveNet_fconf", ans_f, err_s)]:
            e = ans & err
            ex[name] = dict(answered_errors=int(e.sum()), answered_errors_a=float(a[e].mean()),
                            answered_errors_easy=int((a[e] >= 0.9).sum()))
        g_only, f_only = ans_s & ~ans_f, ans_f & ~ans_s
        ex["answered_by_g_only"] = dict(n=int(g_only.sum()), error=float(err_s[g_only].mean()), a=float(a[g_only].mean()))
        ex["answered_by_fconf_only"] = dict(n=int(f_only.sum()), error=float(err_s[f_only].mean()), a=float(a[f_only].mean()))
        d["exploratory"] = ex
        summary["by_coverage"][c] = d

        for i, name in enumerate(["Baseline", "SelectiveNet"]):
            m = d[name]
            lo, hi = m["gap_ci"]
            rows.append([f"{100 * c:.0f}\\%" if i == 0 else "", name, pct(m["a_answered"]), pct(m["a_rejected"]),
                         f"{100 * m['gap']:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]",
                         f"{pct(m['ambiguous_rejected'], 0)} ({m['ambiguous_rejected_n']})"])
        lo, hi = d["diff_sn_minus_base"]["ci"]
        rows.append(["", "\\emph{Difference}", "", "",
                     f"${signed(d['diff_sn_minus_base']['gap'])}$ $[{signed(lo)}, {signed(hi)}]$", ""])
        if c != coverages[-1]:
            rows.append("\\midrule")

    write(out / "tables/abstain_gap.tex", table(
        "Mean human agreement $\\bar a$ (\\%) on the test images each method answers and rejects at matched "
        "coverage, the gap $\\Delta$ (Eq.~\\eqref{eq:gap}, percentage points) with its 95\\% bootstrap interval, "
        f"and the share of the {ambiguous.sum()} ambiguous images ($a(x) < 0.5$) that each method rejects. "
        "\\emph{Difference} is SelectiveNet minus baseline.",
        "tab:abstain-gap",
        ["Coverage", "Method", two("$\\bar a$", "answered"), two("$\\bar a$", "rejected"),
         two("$\\Delta$", "{[95\\% interval]}"), two("Ambiguous", "rejected (\\%)")], rows, "llcccc"))

    # ---- per class at c = 0.8 --------------------------------------------------------------------------
    if 0.8 in masks:
        cls, cls_rows, m8 = {}, [], masks[0.8]
        for k, name in enumerate(CLASSES):
            sel = y == k
            r_b, r_s, r_f = [float((~m8[key])[sel].mean()) for key in ["Baseline", "SelectiveNet", "SelectiveNet_fconf"]]
            cls[name] = dict(agreement=float(a[sel].mean()), rejected_baseline=r_b, rejected_sn=r_s, rejected_sn_fconf=r_f)
            cls_rows.append([name, pct(a[sel].mean()), pct(r_b), pct(r_s), pct(r_f)])
        summary["by_class_c0.8"] = cls
        write(out / "tables/abstain_class.tex", table(
            "Mean human agreement and the percentage of test images rejected by each method, per class, "
            "at matched coverage $c = 0.8$ (1{,}000 test images per class; 20\\% are rejected overall). "
            "The last column ranks SelectiveNet's images by the confidence of its prediction head $f$ instead of by $g$.",
            "tab:abstain-class", ["Class", two("Human", "agreement (\\%)"), two("Baseline", "rejects (\\%)"),
                                  two("SelectiveNet", "rejects (\\%)"), two("Conf.\\ of $f$", "rejects (\\%)")], cls_rows, "lcccc"))

        # exploratory: answered errors by predicted class, and error detection within each predicted class
        sn8, err8 = snets[0.8]["test"], snets[0.8]["test"]["err"].astype(bool)
        pred = sn8["pred"]
        summary["by_predicted_class_c0.8"] = {
            name: dict(answered_errors_g=int((m8["SelectiveNet"] & err8 & (pred == k)).sum()),
                       answered_errors_fconf=int((m8["SelectiveNet_fconf"] & err8 & (pred == k)).sum()),
                       auroc_g=error_auroc(sn8["g_logit"][pred == k], err8[pred == k]),
                       auroc_fconf=error_auroc(sn8["sr"][pred == k], err8[pred == k]))
            for k, name in enumerate(CLASSES)}

    # ---- example images: highest and lowest score per method (rule-based, not hand-picked) ----------
    if 0.8 in snets:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        sn8 = snets[0.8]["test"]
        methods = [("Baseline", base["test"]["sr"], base["test"]["pred"]),
                   ("SelectiveNet ($g$)", sn8["g_logit"], sn8["pred"])]
        n = N_EXAMPLES
        fig, axes = plt.subplots(4, n, figsize=(5.5, 3.3))
        examples = {}
        for m, (name, score, pred) in enumerate(methods):
            order = np.argsort(-score, kind="stable")            # ties broken by test index
            low = np.argsort(score, kind="stable")[:n]
            n_tied_low = int((score == score[low[0]]).sum())
            examples[name] = dict(highest=order[:n].tolist(), lowest=low.tolist(), n_tied_lowest=n_tied_low)
            for r, (which, idx) in enumerate([("highest", order[:n]), ("lowest", low)]):
                row = 2 * m + r
                for j, i in enumerate(idx):
                    ax = axes[row, j]
                    ax.imshow(images[i], interpolation="nearest")
                    ax.set_xticks([]); ax.set_yticks([])
                    wrong = pred[i] != y[i]
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                    if wrong:
                        ax.add_patch(Rectangle((-0.5, -0.5), 32, 32, fill=False, ec="#d62728", lw=2.2))
                    lab = f"{SHORT[y[i]]}" + (f"$\\to${SHORT[pred[i]]}" if wrong else "")
                    ax.set_xlabel(f"{lab}\n$a$ = {a[i]:.2f}", fontsize=5.5, labelpad=1.5,
                                  color="#d62728" if wrong else "black")
                axes[row, 0].set_ylabel(f"{name}\n{which}", fontsize=6, rotation=0, ha="right", va="center",
                                        labelpad=4)
        summary["examples_c0.8"] = examples
        fig.subplots_adjust(left=0.17, right=0.995, top=0.995, bottom=0.06, wspace=0.08, hspace=0.62)
        (out / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "figures/abstain_examples.pdf")
        plt.close(fig)
        print(f"  wrote {(out / 'figures/abstain_examples.pdf').relative_to(ROOT)}; ties at the lowest score: "
              + ", ".join(f"{k} {v['n_tied_lowest']}" for k, v in examples.items()))

    # ---- terminal summary ----------------------------------------------------------------------------
    print("\nAbstention analysis (percent):")
    for c, d in summary["by_coverage"].items():
        for name in ["Baseline", "SelectiveNet"]:
            m = d[name]
            print(f"  c={c} {name:12s} a answered {pct(m['a_answered'])}, rejected {pct(m['a_rejected'])}, "
                  f"Delta {100 * m['gap']:.1f} [{100 * m['gap_ci'][0]:.1f}, {100 * m['gap_ci'][1]:.1f}], "
                  f"ambiguous rejected {pct(m['ambiguous_rejected'])}% ({m['ambiguous_rejected_n']})")
        dd = d["diff_sn_minus_base"]
        print(f"  c={c} Delta SN - baseline {signed(dd['gap'])} [{signed(dd['ci'][0])}, {signed(dd['ci'][1])}]")
    write(out / "tables/abstain_summary.json", json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
