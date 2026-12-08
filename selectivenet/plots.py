"""
Static figures.   OWNER: Reina   (STATUS: implemented)

Both functions take `res` from `selectivenet.outputs.load_all()` and return a matplotlib Figure
(do NOT call plt.show() inside; the notebook does that). They must work with whatever subset of
models is present, and must not need torch or a GPU.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from . import metrics
from .evaluate import _calibrated

SR_COLOR = "black"
SN_COLORS = {0.7: "#e76624", 0.8: "#c0392b", 0.9: "#8e44ad"}   # fallback below for other coverages


def _label(name, scores, err, plain):
    """Legend text; the AURC number is left out of the plain-language version."""
    return name if plain else f"{name}  (AURC {100 * metrics.aurc(scores, err):.2f})"


def plot_risk_coverage(res, xlim=(0.5, 1.0), show_sn_confidence=False, plain_labels=False):
    """
    Risk-coverage curves on the test set: Softmax Response (black) + one curve per SelectiveNet,
    with a dot at each model's own target coverage (calibrated threshold from val).
    Legend shows AURC. Ported from explainer.ipynb cell 37.

    Args:
        xlim: coverage range to show.
        show_sn_confidence: also draw, dashed, each SelectiveNet ranked by its own confidence (SR on its f)
            instead of g. Separates "worse selector" from "worse classifier".
        plain_labels: wording for non-experts (blog / web page) instead of technical names.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    base = res.get("baseline")
    if base is not None:
        cv, rk = metrics.risk_coverage_curve(base["test"]["sr"], base["test"]["err"])
        name = "Baseline: skip if not confident" if plain_labels else "Softmax Response (baseline)"
        ax.plot(cv, 100 * rk, color=SR_COLOR, lw=2,
                label=_label(name, base["test"]["sr"], base["test"]["err"], plain_labels))

    for i, (c, snet) in enumerate(sorted(res["selectivenet"].items())):
        color = SN_COLORS.get(c, f"C{i + 1}")
        t = snet["test"]
        cv, rk = metrics.risk_coverage_curve(t["g_logit"], t["err"])
        name = f"SelectiveNet trained for {c:.0%}" if plain_labels else f"SelectiveNet c={c}, ranked by g"
        ax.plot(cv, 100 * rk, color=color, lw=2,
                label=_label(name, t["g_logit"], t["err"], plain_labels))
        cov, risk, _ = _calibrated(snet, "g_logit", c)
        ax.scatter([cov], [100 * risk], color=color, s=60, zorder=5, edgecolors="k")
        if show_sn_confidence:
            cv, rk = metrics.risk_coverage_curve(t["sr"], t["err"])
            name = (f"SelectiveNet {c:.0%}, but skip if not confident" if plain_labels
                    else f"SelectiveNet c={c}, ranked by confidence (SR on f)")
            ax.plot(cv, 100 * rk, color=color, lw=1.5, ls="--",
                    label=_label(name, t["sr"], t["err"], plain_labels))

    ax.set_xlim(*xlim)
    ax.set_ylim(bottom=0)
    if plain_labels:
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlabel("Share of photos the AI answers  (coverage)")
        ax.set_ylabel("Mistakes among answered photos (%)")
        ax.set_title("Answering more photos means more mistakes. Lower line = better.")
    else:
        ax.set_xlabel("Coverage")
        ax.set_ylabel("Selective risk (% error)")
        ax.set_title("Risk-coverage curves on the CIFAR-10 test set (lower is better)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def difficult_examples_grid(res, test_images, classes, c=0.8, n_show=8, seed=0):
    """
    Grid of difficult examples at coverage c (SelectiveNet trained for c, SR calibrated to c):
        row 1: accepted by SelectiveNet only     row 2: accepted by SR only
        row 3: rejected by both                  row 4: accepted by both but still a mistake
    Each image titled with true label, both predictions (check/cross), g(x) and kappa(x) (SR confidence).
    Ported from the image-grid half of explainer.ipynb cell 41.

    Args:
        test_images: uint8 array (10000, 32, 32, 3) in CIFAR-10 test order (selectivenet.data.load_test_images).
        classes: class names.
    """
    base, snet = res["baseline"], res["selectivenet"][c]
    B, S = base["test"], snet["test"]
    _, _, acc_sn = _calibrated(snet, "g_logit", c)
    _, _, acc_sr = _calibrated(base, "sr", c)
    wrong_any = (S["err"] == 1) | (B["err"] == 1)
    groups = [("Accepted by\nSelectiveNet only", np.where(acc_sn & ~acc_sr)[0]),
              ("Accepted by\nSR only", np.where(~acc_sn & acc_sr)[0]),
              ("Rejected\nby both", np.where(~acc_sn & ~acc_sr)[0]),
              ("Accepted by both,\nbut a mistake", np.where(acc_sn & acc_sr & wrong_any)[0])]

    short = {"airplane": "plane", "automobile": "car"}
    name = lambda k: short.get(classes[k], classes[k])   # noqa: E731
    y = S["y"]
    rng = np.random.RandomState(seed)
    fig, axes = plt.subplots(len(groups), n_show, figsize=(1.9 * n_show, 2.6 * len(groups)), squeeze=False)
    for r, (title, idx) in enumerate(groups):
        chosen = rng.choice(idx, size=min(n_show, len(idx)), replace=False) if len(idx) else []
        for j in range(n_show):
            ax = axes[r, j]
            ax.axis("off")
            if j < len(chosen):
                i = chosen[j]
                mark = lambda p: "✓" if p == y[i] else "✗"   # noqa: E731
                ax.imshow(test_images[i])
                ax.set_title(f"true: {name(y[i])}\n"
                             f"SN: {name(S['pred'][i])} {mark(S['pred'][i])}  g={S['g'][i]:.2f}\n"
                             f"SR: {name(B['pred'][i])} {mark(B['pred'][i])}  κ={B['sr'][i]:.2f}",
                             fontsize=7)
        axes[r, 0].text(-0.12, 0.5, f"{title}\n(n={len(idx)})", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=10)
    fig.subplots_adjust(left=0.13, hspace=0.75, wspace=0.15)
    return fig


def plot_explained(res, c=0.8, with_twist=False, xlim=(0.5, 1.0)):
    """
    Plain-language risk-coverage chart for the blog / web page: no legend (lines are labelled directly),
    a vertical guide at coverage c with each method's mistake rate written next to it.

    Args:
        c: which trained SelectiveNet to show, and where to draw the guide line.
        with_twist: also draw the SelectiveNet ranked by its own confidence (dashed), for Question 2.
    """
    base, snet = res["baseline"], res["selectivenet"][c]
    lines = [("Baseline: skip if not confident", base["test"]["sr"], base["test"]["err"], base, "sr",
              SR_COLOR, "-"),
             ("SelectiveNet: its own\n\"should I answer?\" part", snet["test"]["g_logit"], snet["test"]["err"],
              snet, "g_logit", SN_COLORS.get(c, "C1"), "-")]
    if with_twist:
        lines.append(("SelectiveNet's AI + the baseline's rule\n(skip if not confident)", snet["test"]["sr"], snet["test"]["err"],
                      snet, "sr", SN_COLORS.get(c, "C1"), "--"))

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.axvline(c, color="gray", lw=1, ls=":")
    values = []
    for name, scores, err, model, key, color, ls in lines:
        cv, rk = metrics.risk_coverage_curve(scores, err)
        ax.plot(cv, 100 * rk, color=color, lw=2.2, ls=ls, label=name)
        cov, risk, _ = _calibrated(model, key, c)
        ax.scatter([cov], [100 * risk], color=color, s=55, zorder=5, edgecolors="k")
        values.append((name.replace("\n", " "), risk, color))
    ax.legend(loc="upper left", fontsize=10, frameon=True, handlelength=3)
    # one box with the numbers at coverage c, placed left of the guide line, below the legend
    ax.text(0.03, 0.66, f"When the AI answers {c:.0%} of photos:", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top")
    for k, (name, risk, color) in enumerate(values):
        short = name.split(":")[0] if ":" in name else "SelectiveNet's AI + the baseline's rule"
        ax.text(0.03, 0.66 - 0.06 * (k + 1), f"{100 * risk:.1f} wrong per 100 answers  ({short})",
                transform=ax.transAxes, fontsize=10, color=color, va="top")
    ax.text(c, 0.2, f" {c:.0%} ", ha="center", va="bottom", fontsize=9, color="gray",
            bbox=dict(facecolor="white", edgecolor="none"))
    ax.set_xlim(*xlim)
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("How many of the photos the AI answers  →  more")
    ax.set_ylabel("Wrong answers per 100 answered photos")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
