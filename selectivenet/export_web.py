"""
Convert saved results into the files the web demo (docs/) loads.   OWNER: Sruthilaya

    python -m selectivenet.export_web                    # REAL results from results/  -> docs/data/        (commit this)
    python -m selectivenet.export_web --mock             # SYNTHETIC, for UI work      -> docs/data-mock/   (git-ignored)
    python -m selectivenet.export_web --mock-results     # also write synthetic results/-style files to results-mock/
                                                         # so evaluate.py / plots.py can be developed before training ends

The page loads docs/data/results.json if it exists, otherwise docs/data-mock/results.json (and then shows a red MOCK banner).
The browser recomputes thresholds, risk-coverage curves and CIs from the raw scores, so the page needs no server logic and no GPU.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import CLASSES, DATA_DIR, MAIN_TAGS, ROOT, RESULTS_DIR, TARGET_COVERAGES, tag_for

WEB_DIR = ROOT / "docs"
MOCK_RESULTS_DIR = ROOT / "results-mock"
COLS, TILE = 40, 32


def _r(a, nd):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def _mock_split(rng, n, noise, pull, labels=None):
    """One split of synthetic outputs with exactly the keys of the results contract (see outputs.py)."""
    d = rng.randn(n)                                    # hidden per-image difficulty
    err = rng.rand(n) < 1 / (1 + np.exp(-(1.6 * d - 2.2)))
    y = labels if labels is not None else rng.randint(0, 10, n)
    pred = np.where(err, (y + rng.randint(1, 10, n)) % 10, y)
    sr = np.clip(1 / (1 + np.exp(-(2.5 - 1.3 * d + noise * rng.randn(n)))), 0, 1 - 1e-9)
    g_logit = 3.0 - pull * d + noise * 0.8 * rng.randn(n)
    probs = rng.dirichlet(np.ones(10) * 0.3, n)
    probs[np.arange(n), pred] += 2.5 * sr
    probs = (probs / probs.sum(1, keepdims=True)).astype(np.float32)
    return {"y": y, "pred": pred, "err": (pred != y).astype(float), "sr": sr, "probs": probs,
            "g_logit": g_logit, "g": 1 / (1 + np.exp(-g_logit))}


def make_mock(y, seed=0):
    """
    Synthetic results in the same shape as outputs.load_all(). NOT real results: for UI / code development only.
    The baseline has no selection head, so it has no g / g_logit (like the real baseline).
    """
    rng = np.random.RandomState(seed)
    base = {s: _mock_split(rng, n, 0.9, 0, y if s == "test" else None) for s, n in (("test", len(y)), ("val", 5000))}
    for s in base:
        base[s].pop("g_logit"), base[s].pop("g")
    res = {"baseline": {**base, "history": [], "meta": {"mock": True}}, "selectivenet": {}}
    for c in TARGET_COVERAGES:
        pull = 1.0 + c / 4
        res["selectivenet"][c] = {
            "test": _mock_split(rng, len(y), 0.8, pull, y), "val": _mock_split(rng, 5000, 0.8, pull),
            "history": [], "meta": {"mock": True, "coverage": c, "epochs": 0}}
    return res


def write_mock_results(res, results_dir=MOCK_RESULTS_DIR):
    """Write mock results with outputs.save_results, so outputs.load_all(results_dir) reads them back."""
    from .outputs import save_results
    models = [("baseline", res["baseline"])] + [(tag_for("selectivenet", c), m) for c, m in res["selectivenet"].items()]
    for tag, m in models:
        save_results(tag, m["val"], m["test"], m["history"], m["meta"], results_dir)
    print(f"wrote synthetic results to {results_dir} (read with outputs.load_all('{results_dir}'))")


def placeholder_images(n=10000, seed=0):
    """Smooth coloured blobs standing in for photos when CIFAR-10 is unavailable (mock mode only)."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:32, 0:32] / 31.0
    out = np.empty((n, 32, 32, 3), dtype=np.uint8)
    for i in range(n):
        cx, cy, r = rng.rand(), rng.rand(), 0.25 + 0.4 * rng.rand()
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r * 0.3))[..., None]
        out[i] = np.clip(255 * (blob * rng.rand(3) + (1 - blob) * rng.rand(3) * 0.5), 0, 255)
    return out


def build(res, images, labels, classes, out_dir=None, mock=False, n_sample=COLS * 30, seed=0):
    """Write results.json + images.png into out_dir (default docs/data, or docs/data-mock when mock)."""
    from PIL import Image

    out = Path(out_dir) if out_dir else WEB_DIR / ("data-mock" if mock else "data")
    out.mkdir(parents=True, exist_ok=True)
    idx = np.sort(np.random.RandomState(seed).choice(len(labels), n_sample, replace=False))

    sprite = np.zeros((n_sample // COLS * TILE, COLS * TILE, 3), dtype=np.uint8)
    for k, i in enumerate(idx):
        r, c = divmod(k, COLS)
        sprite[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = images[i]
    Image.fromarray(sprite).save(out / "images.png", optimize=True)

    def pack(m, with_g):
        t, v = m["test"], m["val"]
        d = {"test_pred": np.asarray(t["pred"]).astype(int).tolist(), "test_sr": _r(t["sr"], 4), "val_sr": _r(v["sr"], 4)}
        d["probs"] = _r(t["probs"][idx], 3)           # softmax of f, for the display sample only
        if with_g:
            d["test_g"] = _r(t["g_logit"], 3)
            d["val_g"] = _r(v["g_logit"], 3)
            d["meta"] = m.get("meta", {})
        return d

    data = {"mock": mock, "classes": list(classes), "y": np.asarray(labels).astype(int).tolist(), "sample": idx.tolist(),
            "sprite": {"file": f"{out.name}/images.png", "cols": COLS, "tile": TILE},
            "baseline": pack(res["baseline"], False),
            "selectivenet": {str(c): pack(m, True) for c, m in res["selectivenet"].items()}}
    (out / "results.json").write_text(json.dumps(data, separators=(",", ":")))
    size = (out / "results.json").stat().st_size / 1e6
    print(f"wrote {out}/results.json ({size:.1f} MB) and images.png; mock={mock}; "
          f"models: baseline + SelectiveNet c={sorted(res['selectivenet'])}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="synthetic data for UI development only")
    p.add_argument("--mock-results", action="store_true", help="also write synthetic results/-style files to results-mock/")
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    args = p.parse_args()

    from .outputs import load_all
    if args.mock or args.mock_results:
        if (DATA_DIR / "cifar-10-batches-py").exists():
            from .data import load_test_images
            images, labels, classes = load_test_images()
        else:
            images, labels, classes = placeholder_images(), np.random.RandomState(0).randint(0, 10, 10000), CLASSES
            print("CIFAR-10 not downloaded: using PLACEHOLDER tiles (mock mode only)")
        res = make_mock(labels)
        if args.mock_results:
            write_mock_results(res)
        if args.mock:
            build(res, images, labels, classes, mock=True)
        return

    res = load_all(args.results_dir, main_tags=MAIN_TAGS)
    if res["baseline"] is None or not res["selectivenet"]:
        raise SystemExit("results/ is missing the baseline or any SelectiveNet. Train first, or use --mock.")
    from .data import load_test_images
    images, labels, classes = load_test_images()
    build(res, images, labels, classes, mock=False)


if __name__ == "__main__":
    main()
