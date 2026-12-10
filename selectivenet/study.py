"""
Study runner: score trained models on corrupted test images and keep EVERY per-image prediction.

    python -m selectivenet.study                    # every checkpoint in checkpoints/ that has results/<tag>/val.npz
    python -m selectivenet.study --tags baseline selectivenet_c0.9 baseline_corr selectivenet_c0.9_corr

Writes results/study/<tag>.npz:
    y (N,)  kinds, levels (C,)  [condition i = (kinds[i], levels[i]); the clean images are ('clean', 0)]
    pred (C,N) int8   sr (C,N) float32   g_logit (C,N) float32 (SelectiveNet only)
    tau_sr, tau_g     thresholds calibrated on the CLEAN 5,000 validation images for the target coverage (kept fixed)
    coverage          the target coverage
All models see exactly the same corrupted images (seeded), so any difference between them is the model, not the noise.
Corruptions: noise, blur, occlusion (the ones corruption-trained models see) and mist (held out, never trained on).
The analysis (tables) lives in selectivenet/study_analysis.py and needs no GPU.
"""
import argparse
from pathlib import Path

import numpy as np

from . import metrics
from .config import CKPT_DIR, RESULTS_DIR


def conditions():
    from .corruptions import ALL_SEVERITIES
    out = [("clean", 0)]
    for kind, levels in ALL_SEVERITIES.items():
        out += [(kind, lv) for lv in levels if lv != 0]
    return out


def discover_tags(results_dir=RESULTS_DIR, ckpt_dir=CKPT_DIR):
    """Tags with both a checkpoint and clean validation outputs (needed for the thresholds).
    Only the baseline and the c=0.9 SelectiveNet family: the study is at coverage 0.9, and mixing c=0.7/0.8 models into
    one arm would blur the averages."""
    return sorted(p.stem for p in Path(ckpt_dir).glob("*.pt")
                  if (p.stem.startswith("baseline") or p.stem.startswith("selectivenet_c0.9"))
                  and "_ln" not in p.stem                       # label-noise experiment models have their own analysis
                  and (Path(results_dir) / p.stem / "val.npz").exists())


def run_study(tags, coverage=0.9, results_dir=RESULTS_DIR, ckpt_dir=CKPT_DIR, out_dir=None, bs=500, seed=0):
    import torch
    from .corruptions import corrupted_batches
    from .data import load_test_images
    from .models import SelectiveNet, StandardClassifier
    from .outputs import collect_outputs, load_tag
    out_dir = Path(out_dir or Path(results_dir) / "study"); out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw, labels, _ = load_test_images()
    conds = conditions()
    nets, taus, store = {}, {}, {}
    for tag in tags:
        is_sn = not tag.startswith("baseline")
        net = SelectiveNet() if is_sn else StandardClassifier()
        net.load_state_dict(torch.load(Path(ckpt_dir) / f"{tag}.pt", map_location=dev)); nets[tag] = net.eval().to(dev)
        val = load_tag(tag, results_dir)["val"]
        taus[tag] = (metrics.calibrate_threshold(val["sr"], coverage),
                     metrics.calibrate_threshold(val["g_logit"], coverage) if is_sn else float("nan"))
        store[tag] = {"pred": np.zeros((len(conds), len(labels)), np.int8), "sr": np.zeros((len(conds), len(labels)), np.float32),
                      "g_logit": np.full((len(conds), len(labels)), np.nan, np.float32)}
    for ci, (kind, level) in enumerate(conds):
        batches = corrupted_batches(raw, labels, "noise" if kind == "clean" else kind, level, bs=bs, seed=seed)
        for tag, net in nets.items():
            o = collect_outputs(net, batches, dev)
            store[tag]["pred"][ci], store[tag]["sr"][ci] = o["pred"], o["sr"]
            if "g_logit" in o:
                store[tag]["g_logit"][ci] = o["g_logit"]
        print(f"[{ci + 1}/{len(conds)}] {kind} {level}", flush=True)
    for tag in tags:
        np.savez_compressed(out_dir / f"{tag}.npz", y=np.asarray(labels), kinds=np.array([c[0] for c in conds]),
                            levels=np.array([c[1] for c in conds], float), tau_sr=taus[tag][0], tau_g=taus[tag][1],
                            coverage=coverage, **store[tag])
    print(f"wrote {len(tags)} files to {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="*", help="default: every checkpoint that has validation outputs")
    p.add_argument("--coverage", type=float, default=0.9)
    p.add_argument("--results-dir", default=str(RESULTS_DIR))
    p.add_argument("--ckpt-dir", default=str(CKPT_DIR))
    a = p.parse_args()
    tags = a.tags or discover_tags(a.results_dir, a.ckpt_dir)
    if not tags:
        p.error("no models found (need checkpoints/<tag>.pt and results/<tag>/val.npz)")
    print("models:", tags)
    run_study(tags, a.coverage, a.results_dir, a.ckpt_dir)


if __name__ == "__main__":
    main()
