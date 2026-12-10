"""Round-2 experiment C: can g find training labels that are wrong?  Protocol: STUDY_PROTOCOL.md, "Addendum: round 2".

    python -m selectivenet.label_noise score     # after training baseline_ln10_s1 and selectivenet_c0.9_ln10_s1
    python -m selectivenet.label_noise analyse   # after training the three filtered baselines

score   : AUROC (flipped vs clean labels) for g, the SelectiveNet's loss, the baseline's loss; writes the three drop lists.
analyse : test error of the baseline trained on noisy labels, with 10% dropped by g / by loss / at random; paired bootstrap.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import CKPT_DIR, RESULTS_DIR
from .diagnose import auroc

RATE = 0.10
NOISY_BASE, NOISY_SN = "baseline_ln10_s1", "selectivenet_c0.9_ln10_s1"
OUT = Path(RESULTS_DIR) / "label_noise"


def drop_sets(flipped, g_logit, loss_base, k, seed=0):
    """Indices (positions in the training pool) of the k most suspect images by g, by baseline loss, and at random."""
    return {"g": np.argsort(g_logit, kind="stable")[:k],
            "loss": np.argsort(-loss_base, kind="stable")[:k],
            "rand": np.random.RandomState(seed).permutation(len(flipped))[:k]}


def paired_boot_auroc_diff(flipped, s_a, s_b, n_boot=300, seed=0):
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(n_boot):
        i = rng.randint(0, len(flipped), len(flipped))
        a, b = auroc(s_a[i], flipped[i]), auroc(s_b[i], flipped[i])
        d.append(a - b)
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def score():
    import torch
    from .data import load_train_plain
    from .models import SelectiveNet, StandardClassifier
    from .outputs import collect_outputs

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, idx, noisy, flipped = load_train_plain(RATE)
    res = {}
    for name, net in ((NOISY_BASE, StandardClassifier()), (NOISY_SN, SelectiveNet())):
        net.load_state_dict(torch.load(Path(CKPT_DIR) / f"{name}.pt", map_location=dev))
        o = collect_outputs(net, loader, dev)
        res[name] = {"loss": -np.log(np.clip(o["probs"][np.arange(len(noisy)), noisy], 1e-12, 1.0)), **o}
    g = res[NOISY_SN]["g_logit"]; lb = res[NOISY_BASE]["loss"]; ls = res[NOISY_SN]["loss"]
    fl = flipped.astype(float)                       # "err" in auroc(): 1 = flipped; higher score = more likely clean
    scores = {"g": g, "baseline_loss": -lb, "selectivenet_loss": -ls}
    out = {"flipped_share": float(fl.mean()), "n": int(len(fl)),
           "auroc": {k: auroc(v, fl) for k, v in scores.items()},
           "g_minus_baseline_loss": {"diff": auroc(g, fl) - auroc(-lb, fl), "ci": paired_boot_auroc_diff(fl, g, -lb)}}
    k = int(round(RATE * len(fl)))
    OUT.mkdir(parents=True, exist_ok=True)
    out["dropped_that_were_flipped"] = {}
    for name, pos in drop_sets(fl, g, lb, k).items():
        np.save(OUT / f"drop_{name}.npy", idx[pos])
        out["dropped_that_were_flipped"][name] = float(fl[pos].mean())
    out["training_error_on_given_labels"] = {n: float((res[n]["pred"] != noisy).mean()) for n in res}
    (OUT / "scores.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def analyse(n_boot=1000, seed=0):
    from .outputs import load_tag
    tags = {"noisy, nothing dropped": NOISY_BASE, "drop 10% by g": "baseline_ln10_dropg_s1",
            "drop 10% by baseline loss": "baseline_ln10_droploss_s1", "drop 10% at random": "baseline_ln10_droprand_s1",
            "clean labels (reference)": "baseline_s1"}
    err = {k: load_tag(t, RESULTS_DIR)["test"]["err"] for k, t in tags.items() if (Path(RESULTS_DIR) / t / "test.npz").exists()}
    rng = np.random.RandomState(seed)
    boots = [rng.randint(0, 10000, 10000) for _ in range(n_boot)]

    def diff(a, b):
        d = [err[a][i].mean() - err[b][i].mean() for i in boots]
        return {"diff": float(err[a].mean() - err[b].mean()), "ci": [float(x) for x in np.percentile(d, [2.5, 97.5])]}
    out = {"test_error": {k: float(v.mean()) for k, v in err.items()}}
    g = "drop 10% by g"
    if g in err:
        out["g_minus"] = {o: diff(g, o) for o in ("drop 10% by baseline loss", "drop 10% at random", "noisy, nothing dropped") if o in err}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["score", "analyse"])
    {"score": score, "analyse": analyse}[ap.parse_args().step]()
