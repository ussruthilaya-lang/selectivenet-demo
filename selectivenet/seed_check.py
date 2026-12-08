"""Does 'SelectiveNet is worse than confidence rejection' hold across training seeds?

Reads results/<tag>/ for the main run (seed 42) and results/<tag>_s<seed>/ for extra seeds.
Thresholds are calibrated on the 5,000 held-out images and applied to the 10,000 test images.
Run: python -m selectivenet.seed_check
"""
import json
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR
from .metrics import calibrate_threshold, selective_metrics
from .outputs import load_tag


def risk_at(res, score_key, c):
    tau = calibrate_threshold(res["val"][score_key], c)
    return selective_metrics(res["test"][score_key], res["test"]["err"], tau)[1]


def run(coverages=(0.7, 0.8, 0.9), rd=RESULTS_DIR, out="results/seed_check.json"):
    rd = Path(rd)
    rows = []
    for c in coverages:
        sn_main = f"selectivenet_c{c}"
        seeds = [""] + sorted(p.name[len(sn_main):] for p in rd.glob(sn_main + "_s*") if (p / "test.npz").exists())
        for suf in seeds:
            b = "baseline" + suf
            if not (rd / b / "test.npz").exists() or not (rd / (sn_main + suf) / "test.npz").exists():
                continue
            sr = risk_at(load_tag(b, rd), "sr", c)
            sn = risk_at(load_tag(sn_main + suf, rd), "g", c)
            rows.append({"coverage": c, "seed": suf.lstrip("_s") or "42", "sr_risk": sr, "sn_risk": sn, "gap_points": 100 * (sr - sn)})
    for r in rows:
        print(f"c={r['coverage']}  seed {r['seed']:>3}  SR {100*r['sr_risk']:.2f}%  SelectiveNet {100*r['sn_risk']:.2f}%  SR-SN {r['gap_points']:+.2f} pts")
    Path(out).write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    run()
