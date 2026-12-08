"""
Corruption / distribution-shift experiment.   OWNER: Sruthilaya (Tier 2 extension)

OFFLINE script (needs checkpoints/ and torch; CPU is fine, GPU is faster). The demo only LOADS what it writes:
    python -m selectivenet.shift --coverage 0.9         # real checkpoints -> results/shift.csv, results/strips.npz, docs/data/shift.{json,png}
    python -m selectivenet.shift --mock                  # synthetic, UI development only -> docs/data-mock/

Thresholds are calibrated on CLEAN val data (baseline: softmax response; SelectiveNet: g logit) and kept FIXED:
this asks "when images degrade, does the model still know it should step back?".
Default SelectiveNet: c=0.9 (say which one was used when you quote results).

shift.csv columns: kind, level, err_no_reject, cov_SR, risk_SR, cov_SN, risk_SN
strips.npz (see load_strips): ids (K,), kinds (list), levels (list of lists), img (K, nkind, nlev, 32,32,3) uint8,
    sr (K,nkind,nlev), g (K,nkind,nlev) logits, acc_sr / acc_sn (K,nkind,nlev) bool, pred_sr / pred_sn (K,nkind,nlev) int, y (K,)
docs/data/shift.json: the same numbers for the page, with images in shift.png (row = id*nkind+kind, column = level).
"""
import argparse
import json

import numpy as np

from . import metrics
from .config import CKPT_DIR, CLASSES, RESULTS_DIR, ROOT, tag_for
from .corruptions import SEVERITIES

N_STRIPS = 6


def evaluate_shift(predict, raw_test, labels, tau_sr, tau_sn, n_strips=N_STRIPS, seed=0, severities=SEVERITIES, bs=500):
    """
    predict(batches) -> (base_out, sn_out): dicts with y, pred, err, sr (+ g_logit for sn_out), as outputs.collect_outputs gives.
    Returns (rows, strips) where rows = list of dict for shift.csv and strips = dict of arrays (see module docstring).
    """
    import torch
    from .config import MEAN, STD
    from .corruptions import corrupted_batches
    rows, per, imgs = [], {}, {}
    kinds = list(severities)
    m, sd = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    ids = None

    def evaluate(kind, li, level):
        nonlocal ids
        batches = corrupted_batches(raw_test, labels, kind, level, bs=bs, seed=seed)
        b, s = predict(batches)
        c_sr, r_sr, a_sr = metrics.selective_metrics(b["sr"], b["err"], tau_sr)
        c_sn, r_sn, a_sn = metrics.selective_metrics(s["g_logit"], s["err"], tau_sn)
        rows.append({"kind": kind, "level": level, "err_no_reject": float(b["err"].mean()),
                     "cov_SR": c_sr, "risk_SR": r_sr, "cov_SN": c_sn, "risk_SN": r_sn})
        per[(kind, li)] = (b, s)
        if ids is None:     # strips: images the clean models answer (and get right), so we watch the decision change as the image degrades
            ok = np.flatnonzero((b["sr"] >= tau_sr) & (s["g_logit"] >= tau_sn) & (b["err"] == 0))
            ids = np.sort(np.random.RandomState(seed).choice(ok, min(n_strips, len(ok)), replace=False))
        # the strip images are read back from the very batches that were scored (denormalised), so what is shown is what the models saw
        x = torch.stack([batches[i // bs][0][i % bs] for i in ids])
        imgs[(kind, li)] = ((x * sd + m).permute(0, 2, 3, 1).clamp(0, 1).numpy() * 255).round().astype(np.uint8)

    evaluate(kinds[0], 0, severities[kinds[0]][0])
    for kind in kinds:
        for li, level in enumerate(severities[kind]):
            if (kind, li) not in per:
                evaluate(kind, li, level)
    nl = max(len(v) for v in severities.values())
    shape = (len(ids), len(kinds), nl)
    st = {"ids": ids, "kinds": kinds, "levels": [list(severities[k]) for k in kinds], "y": np.asarray(labels)[ids],
          "img": np.zeros(shape + (32, 32, 3), np.uint8), "sr": np.zeros(shape), "g": np.zeros(shape),
          "acc_sr": np.zeros(shape, bool), "acc_sn": np.zeros(shape, bool),
          "pred_sr": np.zeros(shape, int), "pred_sn": np.zeros(shape, int)}
    for ki, kind in enumerate(kinds):
        for li, level in enumerate(severities[kind]):
            b, s = per[(kind, li)]
            st["img"][:, ki, li] = imgs[(kind, li)]
            st["sr"][:, ki, li], st["g"][:, ki, li] = b["sr"][ids], s["g_logit"][ids]
            st["acc_sr"][:, ki, li], st["acc_sn"][:, ki, li] = b["sr"][ids] >= tau_sr, s["g_logit"][ids] >= tau_sn
            st["pred_sr"][:, ki, li], st["pred_sn"][:, ki, li] = b["pred"][ids], s["pred"][ids]
    return rows, st


def load_strips(path=None):
    """Load results/strips.npz into a dict of arrays (layout in the module docstring)."""
    with np.load(path or RESULTS_DIR / "strips.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def export_web(rows, st, coverage, out_dir, mock=False):
    """Write shift.json + shift.png for the page."""
    from PIL import Image
    from pathlib import Path
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    kinds, K, nk = st["kinds"], len(st["ids"]), len(st["kinds"])
    nl = st["img"].shape[2]
    sheet = np.zeros((K * nk * 32, nl * 32, 3), np.uint8)
    for k in range(K):
        for ki in range(nk):
            for li in range(nl):
                r = k * nk + ki
                sheet[r * 32:(r + 1) * 32, li * 32:(li + 1) * 32] = st["img"][k, ki, li]
    Image.fromarray(sheet).save(out / "shift.png", optimize=True)
    rnd = lambda a, n: np.round(np.asarray(a, float), n).tolist()                      # noqa: E731
    curves = {kind: {"levels": SEVERITIES[kind], **{f: rnd([r[f] for r in rows if r["kind"] == kind], 4)
              for f in ("err_no_reject", "cov_SR", "risk_SR", "cov_SN", "risk_SN")}} for kind in kinds}
    strips = [{"id": int(st["ids"][k]), "y": int(st["y"][k]),
               "kinds": {kind: {"sr": rnd(st["sr"][k, ki, :len(SEVERITIES[kind])], 3), "g": rnd(st["g"][k, ki, :len(SEVERITIES[kind])], 2),
                                "acc_sr": st["acc_sr"][k, ki, :len(SEVERITIES[kind])].astype(int).tolist(),
                                "acc_sn": st["acc_sn"][k, ki, :len(SEVERITIES[kind])].astype(int).tolist(),
                                "pred_sr": st["pred_sr"][k, ki, :len(SEVERITIES[kind])].tolist(),
                                "pred_sn": st["pred_sn"][k, ki, :len(SEVERITIES[kind])].tolist(),
                                "row": k * nk + ki} for ki, kind in enumerate(kinds)}} for k in range(K)]
    (out / "shift.json").write_text(json.dumps({"mock": mock, "coverage": coverage, "kinds": kinds, "curves": curves,
                                                "strips": strips, "sheet": f"{out.name}/shift.png", "tile": 32}, separators=(",", ":")))


def run_shift_experiment(coverage=0.9, results_dir=None, ckpt_dir=None, web_dir=None):
    """Evaluate baseline + SelectiveNet(coverage) across corruptions; write results/shift.csv, strips.npz, docs/data/shift.*"""
    import pandas as pd
    import torch
    from .data import load_cifar10, load_test_images
    from .models import SelectiveNet, StandardClassifier
    from .outputs import collect_outputs, load_tag
    results_dir, ckpt_dir = results_dir or RESULTS_DIR, ckpt_dir or CKPT_DIR
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = {}
    for tag, net in ((tag_for("baseline"), StandardClassifier()), (tag_for("selectivenet", coverage), SelectiveNet())):
        net.load_state_dict(torch.load(f"{ckpt_dir}/{tag}.pt", map_location=dev)); nets[tag] = net.eval().to(dev)
    base, sn = nets["baseline"], nets[tag_for("selectivenet", coverage)]
    tau_sr = metrics.calibrate_threshold(load_tag("baseline", results_dir)["val"]["sr"], coverage)
    tau_sn = metrics.calibrate_threshold(load_tag(tag_for("selectivenet", coverage), results_dir)["val"]["g_logit"], coverage)
    raw, labels, _ = load_test_images()
    predict = lambda batches: (collect_outputs(base, list(batches), dev), collect_outputs(sn, list(batches), dev))   # noqa: E731
    rows, st = evaluate_shift(predict, raw, labels, tau_sr, tau_sn)
    pd.DataFrame(rows).to_csv(f"{results_dir}/shift.csv", index=False)
    np.savez_compressed(f"{results_dir}/strips.npz", **{k: np.asarray(v, dtype=object if k in ("kinds", "levels") else None) for k, v in st.items()})
    export_web(rows, st, coverage, web_dir or ROOT / "docs" / "data")
    print(f"wrote {results_dir}/shift.csv, strips.npz and docs/data/shift.json (SelectiveNet c={coverage})")
    return pd.DataFrame(rows)


def make_mock(coverage=0.9, seed=0):
    """Synthetic shift results (UI development ONLY): smooth fake degradation, not measured on any model."""
    rng = np.random.RandomState(seed)
    imgs = (np.clip(rng.rand(N_STRIPS, 3) * 255, 0, 255)[:, None, None, :] * np.ones((N_STRIPS, 32, 32, 3))).astype(np.uint8)
    rows, nl, kinds = [], 6, list(SEVERITIES)
    st = {"ids": np.arange(N_STRIPS), "kinds": kinds, "levels": [SEVERITIES[k] for k in kinds], "y": rng.randint(0, 10, N_STRIPS),
          "img": np.zeros((N_STRIPS, len(kinds), nl, 32, 32, 3), np.uint8), "sr": np.zeros((N_STRIPS, 3, nl)), "g": np.zeros((N_STRIPS, 3, nl)),
          "acc_sr": np.zeros((N_STRIPS, 3, nl), bool), "acc_sn": np.zeros((N_STRIPS, 3, nl), bool),
          "pred_sr": np.zeros((N_STRIPS, 3, nl), int), "pred_sn": np.zeros((N_STRIPS, 3, nl), int)}
    for ki, kind in enumerate(kinds):
        for li in range(nl):
            t = li / (nl - 1)
            rows.append({"kind": kind, "level": SEVERITIES[kind][li], "err_no_reject": 0.1 + 0.5 * t,
                         "cov_SR": coverage - 0.05 * t, "risk_SR": 0.06 + 0.4 * t, "cov_SN": coverage - 0.35 * t, "risk_SN": 0.05 + 0.2 * t})
            st["img"][:, ki, li] = (imgs * (1 - 0.5 * t) + 128 * 0.5 * t).astype(np.uint8)
            st["sr"][:, ki, li] = np.clip(0.97 - 0.3 * t + 0.02 * rng.randn(N_STRIPS), 0, 1)
            st["g"][:, ki, li] = 3 - 5 * t + 0.3 * rng.randn(N_STRIPS)
            st["acc_sr"][:, ki, li], st["acc_sn"][:, ki, li] = st["sr"][:, ki, li] > 0.7, st["g"][:, ki, li] > 0.5
            st["pred_sr"][:, ki, li] = st["pred_sn"][:, ki, li] = st["y"]
    return rows, st


def plot_shift(df):
    """Coverage and selective risk vs severity, one column per corruption kind. Returns a Figure."""
    import matplotlib.pyplot as plt
    kinds = list(dict.fromkeys(df["kind"]))
    fig, axes = plt.subplots(2, len(kinds), figsize=(4 * len(kinds), 6), squeeze=False)
    for j, kind in enumerate(kinds):
        d = df[df["kind"] == kind]
        for i, (a, b, ylab) in enumerate((("cov_SR", "cov_SN", "coverage"), ("risk_SR", "risk_SN", "selective risk"))):
            ax = axes[i, j]
            ax.plot(d["level"], 100 * d[a], color="#338ced", label="confidence"); ax.plot(d["level"], 100 * d[b], color="#e76624", label="SelectiveNet")
            ax.set_ylabel(ylab + " (%)"); ax.set_xlabel(kind); ax.grid(alpha=.3)
        axes[0, j].set_title(kind)
    axes[0, 0].legend(fontsize=8); fig.tight_layout()
    return fig


def plot_strip(strips, index, kind):
    """One test image across severities with both methods' scores + accept/reject titles. Returns a Figure."""
    import matplotlib.pyplot as plt
    kinds = [str(k) for k in strips["kinds"]]; ki, k = kinds.index(kind), int(np.flatnonzero(strips["ids"] == index)[0])
    n = len(strips["levels"][ki])
    fig, axes = plt.subplots(1, n, figsize=(1.8 * n, 2.6), squeeze=False)
    for li in range(n):
        ax = axes[0, li]; ax.imshow(strips["img"][k, ki, li]); ax.axis("off")
        ax.set_title(f"{strips['levels'][ki][li]}\nSR {'✓' if strips['acc_sr'][k, ki, li] else '–'} {strips['sr'][k, ki, li]:.2f}\n"
                     f"SN {'✓' if strips['acc_sn'][k, ki, li] else '–'} {strips['g'][k, ki, li]:.1f}", fontsize=7)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--coverage", type=float, default=0.9)
    p.add_argument("--mock", action="store_true", help="synthetic, for UI development only (docs/data-mock/)")
    args = p.parse_args()
    if args.mock:
        rows, st = make_mock(args.coverage)
        export_web(rows, st, args.coverage, ROOT / "docs" / "data-mock", mock=True)
        print("wrote synthetic docs/data-mock/shift.json")
    else:
        run_shift_experiment(args.coverage)
