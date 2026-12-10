"""
Train one model and write checkpoint + result files.

    python -m selectivenet.train --model baseline
    python -m selectivenet.train --model selectivenet --coverage 0.7
    python -m selectivenet.train --model selectivenet --coverage 0.8 --trainer "Reina"
    python -m selectivenet.train --model selectivenet --coverage 0.8 --alpha 1.0   # Experiment 2

Outputs:
    checkpoints/<tag>.pt        model weights (state dict only, ~15 MB)
    results/<tag>/...           see selectivenet/outputs.py for the file contract
"""
import argparse
import time

import numpy as np
import torch
from tqdm import tqdm

from .config import ALPHA, CKPT_DIR, EPOCHS, LAMBDA, RESULTS_DIR, SEED, tag_for
from .corruptions import corrupt_for_training
from .data import load_cifar10
from .losses import compute_selectivenet_loss, compute_standard_loss
from .models import SelectiveNet, StandardClassifier
from .outputs import collect_outputs, save_results


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(model, loss_fn, train_loader, device, epochs=EPOCHS, lr=0.1, desc="Training", augment=None):
    """SGD (momentum 0.9, nesterov, wd 5e-4) with cosine schedule. Returns (model, history)."""
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    pbar = tqdm(range(epochs), desc=desc)
    for _ in pbar:
        model.train()
        sums, n = {}, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if augment is not None:
                x = augment(x)
            loss, stats = loss_fn(model, x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            stats["loss"] = loss.item()
            for k, v in stats.items():
                sums[k] = sums.get(k, 0.0) + v * len(y)
            n += len(y)
        scheduler.step()
        epoch_stats = {k: v / n for k, v in sums.items()}
        history.append(epoch_stats)
        pbar.set_postfix({k: f"{v:.3f}" for k, v in epoch_stats.items()})
    return model, history


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["baseline", "selectivenet"], required=True)
    p.add_argument("--coverage", type=float, help="target coverage c (selectivenet only)")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--alpha", type=float, default=ALPHA,
                   help="weight of the selective loss; 1 - alpha goes to the helper (auxiliary) head (selectivenet only). "
                        "1.0 switches the helper head off (tag gets _noaux); other non-default values get _a<alpha>, so a main run is never overwritten")
    p.add_argument("--trainer", default="unknown", help="your name, recorded in meta.json")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--train-subset", type=int, default=None, help="DEBUG ONLY: use N training images")
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    p.add_argument("--ckpt-dir", default=str(CKPT_DIR))
    p.add_argument("--seed", type=int, default=SEED, help="training seed; a non-default seed gets a _s<seed> tag so it never overwrites the main run")
    p.add_argument("--augment", choices=["none", "corrupt"], default="none",
                   help="'corrupt': train on noise/blur/occlusion-corrupted images (tag gets _corr); mist is never used in training")
    p.add_argument("--label-noise", type=float, default=0.0, help="flip this share of the training labels (tag gets _ln<percent>)")
    p.add_argument("--drop-file", default=None, help=".npy of training indices to leave out (label-noise experiment)")
    p.add_argument("--drop-name", default="", help="short name for the drop rule, e.g. g / loss / rand (tag gets _drop<name>)")
    p.add_argument("--force", action="store_true", help="retrain even if a checkpoint exists")
    args = p.parse_args()

    if args.model == "selectivenet" and args.coverage is None:
        p.error("--coverage is required for selectivenet")
    if args.alpha != ALPHA and args.model != "selectivenet":
        p.error("--alpha only applies to selectivenet")
    if not 0.0 <= args.alpha <= 1.0:
        p.error("--alpha must be between 0 and 1")
    if args.drop_file and not args.drop_name:
        p.error("--drop-file needs --drop-name")
    variant = "_".join(v for v, on in (("corr", args.augment == "corrupt"), (f"ep{args.epochs}", args.epochs != EPOCHS),
                                       (f"ln{round(100 * args.label_noise)}", args.label_noise > 0),
                                       (f"drop{args.drop_name}", bool(args.drop_file))) if on)   # e.g. selectivenet_c0.9_ep300_s1
    tag = tag_for(args.model, args.coverage, variant=variant, seed=args.seed, alpha=args.alpha if args.model == "selectivenet" else None)

    device = get_device()
    print(f"[{tag}] device={device} epochs={args.epochs} alpha={args.alpha}")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_loader, val_loader, test_loader, _ = load_cifar10(
        num_workers=args.num_workers, train_subset=args.train_subset, pin_memory=device.type == "cuda",
        label_noise=args.label_noise, drop_idx=np.load(args.drop_file) if args.drop_file else None)

    if args.model == "baseline":
        model, loss_fn = StandardClassifier(), compute_standard_loss
    else:
        c, alpha = args.coverage, args.alpha
        model = SelectiveNet()
        loss_fn = lambda m, x, y: compute_selectivenet_loss(m, x, y, c, alpha=alpha)  # noqa: E731

    ckpt_path = f"{args.ckpt_dir}/{tag}.pt"
    from pathlib import Path
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if Path(ckpt_path).exists() and not args.force:
        print(f"[{tag}] found {ckpt_path}, skipping training (use --force to retrain)")
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        history = None
    else:
        augment = corrupt_for_training if args.augment == "corrupt" else None
        model, history = train_model(model, loss_fn, train_loader, device, epochs=args.epochs, desc=tag, augment=augment)
        torch.save(model.state_dict(), ckpt_path)
    minutes = (time.time() - t0) / 60

    val = collect_outputs(model, val_loader, device)
    test = collect_outputs(model, test_loader, device)
    meta = {"tag": tag, "model": args.model, "coverage": args.coverage, "epochs": args.epochs,
            "seed": args.seed, "lambda": LAMBDA, "augment": args.augment,
            "label_noise": args.label_noise, "drop_file": args.drop_file,
            "alpha": args.alpha if args.model == "selectivenet" else None, "trainer": args.trainer,
            "device": str(device), "train_minutes": round(minutes, 1),
            "train_subset": args.train_subset, "full_coverage_test_error": float(test["err"].mean())}
    if history is None:   # re-exporting from an existing checkpoint: keep old history if present
        hist_file = Path(args.results_dir) / tag / "history.json"
        import json
        history = json.loads(hist_file.read_text()) if hist_file.exists() else []
    save_results(tag, val, test, history, meta, args.results_dir)
    print(f"[{tag}] full-coverage test error {100 * test['err'].mean():.2f}%  "
          f"-> wrote {args.results_dir}/{tag}/ and {ckpt_path}")


if __name__ == "__main__":
    main()
