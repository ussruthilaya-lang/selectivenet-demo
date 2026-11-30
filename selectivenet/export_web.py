"""
Convert saved results into the files the web demo (docs/) loads.   OWNER: Sruthilaya

    python -m selectivenet.export_web            # real results from results/
    python -m selectivenet.export_web --mock     # SYNTHETIC scores, only to develop the UI before training finishes

Writes  docs/data/results.json  and  docs/data/images.png  (sprite of the display sample).
The browser recomputes thresholds, risk-coverage curves and CIs from the raw scores, so the page is
live and needs no server and no GPU. In mock mode results.json has "mock": true and the page shows a banner.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import ROOT, RESULTS_DIR, TARGET_COVERAGES, tag_for

WEB_DIR = ROOT / "docs"
COLS, TILE = 40, 32


def _r(a, nd):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def make_mock(y, seed=0):
    """Synthetic scores shaped like real ones. NOT real results. Used only for UI development."""
    rng = np.random.RandomState(seed)

    def one(n, noise, pull, labels=None):
        d = rng.randn(n)                                # hidden per-image difficulty
        err = rng.rand(n) < 1 / (1 + np.exp(-(1.6 * d - 2.2)))
        yy = labels if labels is not None else rng.randint(0, 10, n)
        pred = np.where(err, (yy + rng.randint(1, 10, n)) % 10, yy)
        sr = 1 / (1 + np.exp(-(2.5 - 1.3 * d + noise * rng.randn(n))))
        g = 3.0 - pull * d + noise * 0.8 * rng.randn(n)
        probs = rng.dirichlet(np.ones(10) * 0.3, n)
        probs[np.arange(n), pred] += 2.5 * sr
        probs /= probs.sum(1, keepdims=True)
        return {"pred": pred, "sr": np.clip(sr, 0, 1 - 1e-9), "g_logit": g, "probs": probs}

    res = {"baseline": {"test": one(len(y), 0.9, 0, y), "val": one(5000, 0.9, 0)}, "selectivenet": {}}
    for c in TARGET_COVERAGES:
        res["selectivenet"][c] = {"test": one(len(y), 0.8, 1.0 + c / 4, y), "val": one(5000, 0.8, 1.0 + c / 4),
                                  "meta": {"epochs": 0, "mock": True}}
    return res


def build(res, images, labels, classes, out_dir=WEB_DIR / "data", mock=False, n_sample=COLS * 30, seed=0):
    from PIL import Image

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx = np.sort(np.random.RandomState(seed).choice(len(labels), n_sample, replace=False))

    sprite = np.zeros((n_sample // COLS * TILE, COLS * TILE, 3), dtype=np.uint8)
    for k, i in enumerate(idx):
        r, c = divmod(k, COLS)
        sprite[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = images[i]
    Image.fromarray(sprite).save(out / "images.png", optimize=True)

    def pack(m, with_g):
        t, v = m["test"], m["val"]
        d = {"test_pred": t["pred"].astype(int).tolist(), "test_sr": _r(t["sr"], 4), "val_sr": _r(v["sr"], 4)}
        if "probs" in t:
            d["probs"] = _r(t["probs"][idx], 3)
        if with_g:
            d["test_g"] = _r(t["g_logit"], 3)
            d["val_g"] = _r(v["g_logit"], 3)
            d["meta"] = m.get("meta", {})
        return d

    data = {"mock": mock, "classes": classes, "y": labels.astype(int).tolist(), "sample": idx.tolist(),
            "sprite": {"file": "data/images.png", "cols": COLS, "tile": TILE},
            "baseline": pack(res["baseline"], False),
            "selectivenet": {str(c): pack(m, True) for c, m in res["selectivenet"].items()}}
    (out / "results.json").write_text(json.dumps(data, separators=(",", ":")))
    size = (out / "results.json").stat().st_size / 1e6
    print(f"wrote {out}/results.json ({size:.1f} MB) and images.png; mock={mock}; "
          f"models: baseline + SelectiveNet c={sorted(res['selectivenet'])}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true", help="synthetic scores for UI development only")
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = p.parse_args()

    from .data import load_test_images
    from .outputs import load_all
    images, labels, classes = load_test_images()
    if args.mock:
        res = make_mock(labels)
    else:
        res = load_all(args.results_dir)
        if res["baseline"] is None or not res["selectivenet"]:
            raise SystemExit("results/ is missing the baseline or any SelectiveNet. Train first, or use --mock.")
        # 'probs' (softmax of f) is only needed for display images; derived scores are already in the npz.
    build(res, images, labels, classes, mock=args.mock)


if __name__ == "__main__":
    main()
