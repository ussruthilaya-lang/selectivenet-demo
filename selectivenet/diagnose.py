"""Is g starved of errors to learn from?  Scores every saved model on its own TRAINING images, the 5,000 calibration images
and the test images, and compares how well g and Softmax Response rank wrong answers above right ones (AUROC).

    python -m selectivenet.diagnose                 # every checkpoint found by study.discover_tags
    python -m selectivenet.diagnose --tags selectivenet_c0.9 baseline

Writes results/diagnose/<tag>.json. Evaluation only: nothing is trained or tuned.
Reading it: if the training error is near 0 and g's AUROC on training images is far above its test AUROC,
g had almost nothing to learn from and then memorised it.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .config import CKPT_DIR, DATA_DIR, MEAN, RESULTS_DIR, SPLIT_SEED, STD, VAL_SIZE


def auroc(score, err):
    """Chance that a random right answer scores higher than a random wrong one (1.0 perfect, 0.5 chance)."""
    err = np.asarray(err) > 0.5
    if err.all() or not err.any():
        return None
    ranks = np.empty(len(score)); ranks[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    n_ok, n_bad = (~err).sum(), err.sum()
    return float((ranks[~err].sum() - n_ok * (n_ok + 1) / 2) / (n_ok * n_bad))


def split_stats(out, is_sn):
    err = out["err"]
    s = {"n": int(len(err)), "error": float(err.mean()), "auroc_sr": auroc(out["sr"], err)}
    if is_sn:
        s.update(auroc_g=auroc(out["g_logit"], err), mean_g=float(out["g"].mean()), share_g_above_half=float((out["g"] > 0.5).mean()),
                 g_median=float(np.median(out["g"])))
    return s


def main():
    import torch
    import torchvision
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Subset

    from .models import SelectiveNet, StandardClassifier
    from .outputs import collect_outputs
    from .study import discover_tags

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="*")
    p.add_argument("--num-workers", type=int, default=4)
    args = p.parse_args()
    tags = args.tags or discover_tags()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    train_all = torchvision.datasets.CIFAR10(str(DATA_DIR), train=True, download=True, transform=tf)
    test_set = torchvision.datasets.CIFAR10(str(DATA_DIR), train=False, download=True, transform=tf)
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(train_all))
    loaders = {name: DataLoader(ds, batch_size=500, shuffle=False, num_workers=args.num_workers)
               for name, ds in (("train", Subset(train_all, perm[VAL_SIZE:])), ("val", Subset(train_all, perm[:VAL_SIZE])), ("test", test_set))}

    out_dir = Path(RESULTS_DIR) / "diagnose"; out_dir.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        is_sn = not tag.startswith("baseline")
        net = SelectiveNet() if is_sn else StandardClassifier()
        net.load_state_dict(torch.load(Path(CKPT_DIR) / f"{tag}.pt", map_location=dev))
        res = {name: split_stats(collect_outputs(net, ld, dev), is_sn) for name, ld in loaders.items()}
        (out_dir / f"{tag}.json").write_text(json.dumps(res, indent=1))
        f3 = lambda x: "n/a" if x is None else f"{x:.3f}"   # AUROC is undefined when a split has no mistakes
        line = "  ".join(f"{k}: err {v['error']:.4f} sr {f3(v['auroc_sr'])}" + (f" g {f3(v['auroc_g'])}" if is_sn else "") for k, v in res.items())
        print(f"{tag:34s} {line}")


if __name__ == "__main__":
    main()
