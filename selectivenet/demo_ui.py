"""
The coverage-slider view used by demo.ipynb.   OWNER: Sruthilaya (lead)

Everything is computed from saved result files (no model, no GPU): calibrate both methods on the
val scores to the slider's coverage, apply to test, and show which images are accepted / rejected.
"""
import numpy as np
import matplotlib.pyplot as plt

from .metrics import calibrate_threshold, risk_coverage_curve, selective_metrics

SHORT = {"airplane": "plane", "automobile": "car"}


def _short(classes, k):
    return SHORT.get(classes[k], classes[k])


def nearest_trained(res, c):
    """The trained SelectiveNet target coverage closest to c."""
    return min(res["selectivenet"], key=lambda t: abs(t - c))


def accept_reject_view(res, test_images, classes, coverage=0.8, model_choice="auto", seed=0, n_show=8):
    """
    Compare SelectiveNet and Softmax Response at one coverage.

    Top row: risk-coverage curves with operating points, and score histograms (correct vs wrong) with the threshold.
    Grid: images each method accepts / rejects (random sample of n_show per row).
    """
    base, snets = res["baseline"], res["selectivenet"]
    tc = nearest_trained(res, coverage) if model_choice == "auto" else float(model_choice)
    SV, ST = snets[tc]["val"], snets[tc]["test"]
    BV, BT = base["val"], base["test"]

    tau_sn = calibrate_threshold(SV["g_logit"], coverage)
    tau_sr = calibrate_threshold(BV["sr"], coverage)
    cov_sn, risk_sn, acc_sn = selective_metrics(ST["g_logit"], ST["err"], tau_sn)
    cov_sr, risk_sr, acc_sr = selective_metrics(BT["sr"], BT["err"], tau_sr)
    print(f"Requested coverage {coverage:.2f}   (SelectiveNet trained for c = {tc})")
    print(f"  Softmax Response : test coverage {cov_sr:.3f}, selective risk {100 * risk_sr:.2f}%")
    print(f"  SelectiveNet (g) : test coverage {cov_sn:.3f}, selective risk {100 * risk_sn:.2f}%")
    print(f"  images where the two methods disagree: {(acc_sn ^ acc_sr).sum()}")

    fig = plt.figure(figsize=(17, 4.2))
    ax = fig.add_subplot(1, 3, 1)
    cv, rk = risk_coverage_curve(BT["sr"], BT["err"])
    ax.plot(cv, 100 * rk, color="tab:blue", label="Softmax Response")
    cv, rk = risk_coverage_curve(ST["g_logit"], ST["err"])
    ax.plot(cv, 100 * rk, color="tab:orange", label=f"SelectiveNet (c={tc})")
    ax.scatter([cov_sr], [100 * risk_sr], color="tab:blue", s=50, zorder=5, edgecolors="k")
    ax.scatter([cov_sn], [100 * risk_sn], color="tab:orange", s=50, zorder=5, edgecolors="k")
    ax.axvline(coverage, ls="--", color="gray", lw=1)
    ax.set_xlim(0.5, 1.0); ax.set_ylim(bottom=0)
    ax.set_xlabel("Coverage"); ax.set_ylabel("Selective risk (% error)"); ax.set_title("Risk-Coverage"); ax.legend()

    for pos, scores, res_t, tau, title in [(2, ST["g_logit"], ST, tau_sn, "SelectiveNet: selection logit"),
                                           (3, BT["sr"], BT, tau_sr, "Softmax Response: confidence")]:
        ax = fig.add_subplot(1, 3, pos)
        bins = np.linspace(np.percentile(scores, 0.5), scores.max(), 60)
        ok = res_t["err"] == 0
        ax.hist(scores[ok], bins=bins, alpha=0.6, color="tab:green", label="prediction correct")
        ax.hist(scores[~ok], bins=bins, alpha=0.6, color="tab:red", label="prediction wrong")
        ax.axvline(tau, color="k", lw=1.5, label="threshold (reject left)")
        ax.set_yscale("log"); ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()

    rng = np.random.RandomState(seed)
    rows = [("SelectiveNet\naccepted", np.where(acc_sn)[0], "SN"), ("SelectiveNet\nrejected", np.where(~acc_sn)[0], "SN"),
            ("Softmax Resp.\naccepted", np.where(acc_sr)[0], "SR"), ("Softmax Resp.\nrejected", np.where(~acc_sr)[0], "SR")]
    fig, axes = plt.subplots(len(rows), n_show, figsize=(1.9 * n_show, 2.4 * len(rows)))
    labels = ST["y"]
    for r, (title, idx, who) in enumerate(rows):
        chosen = rng.choice(idx, size=min(n_show, len(idx)), replace=False) if len(idx) else []
        for j in range(n_show):
            a = axes[r, j]; a.axis("off")
            if j < len(chosen):
                i = chosen[j]
                pred = ST["pred"][i] if who == "SN" else BT["pred"][i]
                score = f"g={ST['g'][i]:.2f}" if who == "SN" else f"conf={BT['sr'][i]:.2f}"
                a.imshow(test_images[i])
                a.set_title(f"true: {_short(classes, labels[i])}\npred: {_short(classes, pred)} "
                            f"{'✓' if pred == labels[i] else '✗'}  {score}", fontsize=7)
        axes[r, 0].text(-0.12, 0.5, f"{title}\n(n={len(idx)})", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=10)
    fig.subplots_adjust(left=0.13, hspace=0.7, wspace=0.15)
    plt.show()


def launch(res, test_images, classes):
    """Display the interactive controls (coverage slider, model menu, image-sample slider)."""
    import ipywidgets as widgets
    from IPython.display import display

    options = ["auto"] + [str(c) for c in sorted(res["selectivenet"])]
    cov = widgets.FloatSlider(value=0.8, min=0.5, max=1.0, step=0.01, description="coverage",
                              continuous_update=False, readout_format=".2f")
    menu = widgets.Dropdown(options=options, value="auto", description="SelectiveNet")
    seed = widgets.IntSlider(value=0, min=0, max=20, description="image sample", continuous_update=False)
    out = widgets.interactive_output(
        lambda coverage, model_choice, seed: accept_reject_view(res, test_images, classes, coverage, model_choice, seed),
        {"coverage": cov, "model_choice": menu, "seed": seed})
    display(widgets.HBox([cov, menu, seed]), out)
