"""
Static figures.   OWNER: Reina   (STATUS: first draft by Sruthilaya on Reina's behalf; Reina reviews/edits)

Both functions take `res` from `selectivenet.outputs.load_all()` and return a matplotlib Figure
(no plt.show() inside). They work with whatever subset of models is present; no torch or GPU needed.
"""
import matplotlib.pyplot as plt
import numpy as np

from . import metrics


def _cal(model, c, kind):
    key = "sr" if kind == "sr" else "g_logit"
    tau = metrics.calibrate_threshold(model["val"][key], c)
    return metrics.selective_metrics(model["test"][key], model["test"]["err"], tau)


def plot_risk_coverage(res, xlim=(0.5, 1.0)):
    """Test risk-coverage curves: Softmax Response + one curve per SelectiveNet; dot at each model's target coverage."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if res["baseline"] is not None:
        t = res["baseline"]["test"]; cov, risk = metrics.risk_coverage_curve(t["sr"], t["err"])
        ax.plot(cov, 100 * risk, color="k", label=f"Softmax Response (AURC {100 * metrics.aurc(t['sr'], t['err']):.2f})")
    for c, sn in sorted(res["selectivenet"].items()):
        t = sn["test"]; cov, risk = metrics.risk_coverage_curve(t["g_logit"], t["err"])
        line, = ax.plot(cov, 100 * risk, label=f"SelectiveNet c={c} (AURC {100 * metrics.aurc(t['g_logit'], t['err']):.2f})")
        c_hat, r_hat, _ = _cal(sn, c, "g")
        ax.scatter([c_hat], [100 * r_hat], color=line.get_color(), zorder=3)
    ax.set_xlim(*xlim); ax.set_xlabel("coverage"); ax.set_ylabel("selective risk (%)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def difficult_examples_grid(res, test_images, classes, c=0.8, n_show=8, seed=0):
    """Rows: accepted by SelectiveNet only / by SR only / rejected by both / accepted by both but wrong."""
    base, sn = res["baseline"], res["selectivenet"][c]
    _, _, a_sr = _cal(base, c, "sr"); _, _, a_sn = _cal(sn, c, "g")
    err_sn, err_sr = sn["test"]["err"], base["test"]["err"]
    groups = [("SelectiveNet only", a_sn & ~a_sr), ("Softmax Response only", a_sr & ~a_sn),
              ("rejected by both", ~a_sn & ~a_sr), ("both accept, wrong", a_sn & a_sr & (err_sn > 0))]
    rng = np.random.RandomState(seed)
    fig, axes = plt.subplots(len(groups), n_show, figsize=(1.6 * n_show, 2.0 * len(groups)), squeeze=False)
    for r, (name, mask) in enumerate(groups):
        idx = np.flatnonzero(mask); idx = rng.choice(idx, min(n_show, len(idx)), replace=False) if len(idx) else idx
        for k in range(n_show):
            ax = axes[r, k]; ax.axis("off")
            if k >= len(idx): continue
            i = idx[k]; ax.imshow(test_images[i])
            ok = lambda e: "✓" if e == 0 else "✗"
            ax.set_title(f"{classes[sn['test']['y'][i]]}\nSN {classes[sn['test']['pred'][i]]}{ok(err_sn[i])} "
                         f"SR {classes[base['test']['pred'][i]]}{ok(err_sr[i])}\ng={sn['test']['g'][i]:.2f} κ={base['test']['sr'][i]:.2f}", fontsize=6)
        axes[r, 0].text(-0.1, 0.5, name, transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=8)
    fig.tight_layout()
    return fig
