"""What do the training images that g refuses to commit to look like?  Descriptive only.

    python -m selectivenet.lowest_g [--tag selectivenet_c0.8] [--n 40]

Writes report/figures/lowest_g.png and results/lowest_g.json. Uses the clean training labels.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import CKPT_DIR, RESULTS_DIR

NAMES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def main():
    import torch

    from .data import load_train_plain
    from .models import SelectiveNet
    from .outputs import collect_outputs

    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="selectivenet_c0.8")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--num-workers", type=int, default=0)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, idx, labels, _, raw = load_train_plain(0.0, num_workers=a.num_workers, return_raw=True)
    net = SelectiveNet(); net.load_state_dict(torch.load(Path(CKPT_DIR) / f"{a.tag}.pt", map_location=dev))
    out = collect_outputs(net, loader, dev)
    order = np.argsort(out["g_logit"], kind="stable")           # lowest g first
    low_sr = np.argsort(out["sr"], kind="stable")
    stats = {"tag": a.tag, "train_images": int(len(labels)), "train_error": float(out["err"].mean())}
    for k in (100, 500, 4500):
        stats[f"lowest_{k}"] = {"error": float(out["err"][order[:k]].mean()),
                                "overlap_with_lowest_confidence": float(len(set(order[:k]) & set(low_sr[:k])) / k)}
    stats["lowest_100_true_classes"] = {NAMES[c]: int((labels[order[:100]] == c).sum()) for c in range(10)}
    Path(RESULTS_DIR, "lowest_g.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 8; rows = int(np.ceil(a.n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.8))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, j in zip(axes.ravel(), order[:a.n]):
        ax.imshow(raw[j]); ax.set_title(f"{NAMES[labels[j]]}\nmodel: {NAMES[out['pred'][j]]}", fontsize=7,
                                        color="crimson" if out["err"][j] else "black")
    fig.suptitle(f"The {a.n} training images with the lowest g ({a.tag}); red = the model gets them wrong", fontsize=9)
    Path("report/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("report/figures/lowest_g.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
