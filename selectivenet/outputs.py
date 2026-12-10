"""Turn a trained model into small result files, and load them back (no GPU / no torch needed to load).

Results contract (the demo and everyone's code rely on this):

    results/<tag>/val.npz    5,000 calibration images (fixed split)
    results/<tag>/test.npz   10,000 test images, same order as CIFAR-10 test set
        y        true label
        pred     predicted label (head f)
        err      1.0 if pred != y else 0.0
        sr       Softmax Response confidence max softmax(f)   (all models)
        g_logit  selection logit                              (SelectiveNet only)
        g        sigmoid(g_logit)                             (SelectiveNet only)
        probs    softmax(f), shape (n, 10), float32            (all models; used by the web demo)
    results/<tag>/history.json   per-epoch training stats
    results/<tag>/meta.json      epochs, seed, target coverage, lambda, alpha, who trained it

<tag> is 'baseline' or 'selectivenet_c0.7' / '_c0.8' / '_c0.9'; Experiment 2 adds 'selectivenet_c0.8_a<alpha>' (alpha 1.0 is '_noaux').
"""
import json
from pathlib import Path

import numpy as np

from .config import ALPHA, RESULTS_DIR, TARGET_COVERAGES, tag_for


def collect_outputs(model, batches, device="cpu"):
    """
    Run a model over an iterable of (x, y) batches (a DataLoader or a list) and gather outputs.

    Returns dict of numpy arrays: y, pred, err, sr, and (SelectiveNet) g_logit, g.
    """
    import torch

    model.eval().to(device)
    f_logits, g_logits, ys = [], [], []
    with torch.no_grad():
        for x, y in batches:
            out = model(x.to(device))
            f_logits.append(out["f"].float().cpu())
            ys.append(torch.as_tensor(y))
            if "g_logit" in out:
                g_logits.append(out["g_logit"].float().cpu())

    probs = torch.cat(f_logits).double().softmax(1)   # float64: avoids ties among confident images
    res = {"y": torch.cat(ys).numpy(), "pred": probs.argmax(1).numpy(), "sr": probs.max(1).values.numpy()}
    res["probs"] = probs.float().numpy()
    res["err"] = (res["pred"] != res["y"]).astype(float)
    if g_logits:
        res["g_logit"] = torch.cat(g_logits).double().numpy()
        res["g"] = 1.0 / (1.0 + np.exp(-res["g_logit"]))
    return res


def save_results(tag, val, test, history, meta, results_dir=RESULTS_DIR):
    """Write the files described in the module docstring."""
    d = Path(results_dir) / tag
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "val.npz", **val)
    np.savez_compressed(d / "test.npz", **test)
    (d / "history.json").write_text(json.dumps(history))
    (d / "meta.json").write_text(json.dumps(meta, indent=2))


def load_tag(tag, results_dir=RESULTS_DIR):
    """Load one model's results: {'val': {...}, 'test': {...}, 'history': [...], 'meta': {...}}."""
    d = Path(results_dir) / tag
    out = {}
    for split in ("val", "test"):
        with np.load(d / f"{split}.npz") as z:
            out[split] = {k: z[k] for k in z.files}
    out["history"] = json.loads((d / "history.json").read_text())
    out["meta"] = json.loads((d / "meta.json").read_text())
    return out


def load_all(results_dir=RESULTS_DIR, coverages=TARGET_COVERAGES, main_tags=None):
    """
    Load every available model. Missing models are skipped (so the demo works while teammates are still training).

    Returns:
        {'baseline': {...} or None, 'selectivenet': {0.7: {...}, 0.8: {...}, ...}}
    """
    rd = Path(results_dir)
    if main_tags is None and Path(results_dir) == RESULTS_DIR and not (rd / "baseline" / "test.npz").exists():
        from .config import MAIN_TAGS                       # the canonical main folders were replaced by the teammates' runs (results/README.md)
        main_tags = MAIN_TAGS
    mt = main_tags or {}                                   # optional {"baseline": tag, 0.7: tag, ...}: which folders are the main runs
    btag = mt.get("baseline", "baseline")
    stag = lambda c: mt.get(c, tag_for("selectivenet", c))
    baseline = load_tag(btag, rd) if (rd / btag / "test.npz").exists() else None
    snets = {c: load_tag(stag(c), rd) for c in coverages if (rd / stag(c) / "test.npz").exists()}
    return {"baseline": baseline, "selectivenet": snets}


ALPHAS = [0.25, 0.5, 0.75, 1.0]


def load_alpha_sweep(results_dir=RESULTS_DIR, coverage=0.8, alphas=ALPHAS):
    """
    Experiment 2: SelectiveNets trained for the same coverage with different alpha (auxiliary-loss weight).
    alpha = 0.5 is the main run 'selectivenet_c0.8'. Missing runs are skipped.

    Returns:
        {alpha: {...}, ...}
    """
    rd = Path(results_dir)
    tags = {a: tag_for("selectivenet", coverage, alpha=a) for a in alphas}
    return {a: load_tag(t, rd) for a, t in tags.items() if (rd / t / "test.npz").exists()}
