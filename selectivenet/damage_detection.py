"""Can g (or confidence) tell a damaged image from the same image undamaged?  EXPLORATORY: found while looking at the data, not planned.

For each SelectiveNet in results/study/, the score of the clean image is compared with the score of the same image damaged
(noise, blur, occlusion, mist; middle and strongest level). Both g and Softmax Response (SR, from the same model) are scored:
  AUROC       chance that a clean image scores higher than its damaged copy's group (1.0 perfect, 0.5 chance)
  TPR@5%FPR   share of damaged images flagged when the threshold flags only 5% of clean images
  diff        AUROC(g) - AUROC(SR) with a 95% bootstrap interval over images (clean and damaged copies resampled together)

    python -m selectivenet.damage_detection        # writes results/damage_detection.json
"""
import json
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR
from .diagnose import auroc


def detect(clean, bad):
    """AUROC for 'clean scores higher than damaged' and the damaged share flagged at 5% false alarms."""
    score = np.concatenate([clean, bad])
    label = np.r_[np.zeros(len(clean)), np.ones(len(bad))]
    thr = np.quantile(clean, 0.05)             # flag (score < thr): 5% of clean images
    return auroc(score, label), float((bad < thr).mean())


def paired_diff_ci(g_clean, g_bad, s_clean, s_bad, n_boot=300, seed=0):
    rng = np.random.RandomState(seed)
    n = len(g_clean)
    d = []
    for _ in range(n_boot):
        i = rng.randint(0, n, n)
        d.append(detect(g_clean[i], g_bad[i])[0] - detect(s_clean[i], s_bad[i])[0])
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def main(results_dir=RESULTS_DIR):
    out = {}
    for f in sorted((Path(results_dir) / "study").glob("selectivenet_c0.9*.npz")):
        z = np.load(f, allow_pickle=True)
        kinds = [str(k) for k in z["kinds"]]
        res = {}
        for kind in ("noise", "blur", "occlusion", "mist"):
            idx = [i for i, k in enumerate(kinds) if k == kind]
            for name, i in (("middle", idx[len(idx) // 2]), ("strongest", idx[-1])):
                g0, g1, s0, s1 = z["g_logit"][0], z["g_logit"][i], z["sr"][0], z["sr"][i]
                (ag, tg), (asr, ts) = detect(g0, g1), detect(s0, s1)
                res[f"{kind}/{name}"] = {"level": float(z["levels"][i]), "auroc_g": ag, "auroc_sr": asr, "tpr5_g": tg, "tpr5_sr": ts,
                                         "diff": ag - asr, "diff_ci": paired_diff_ci(g0, g1, s0, s1)}
        out[f.stem] = res
        print(f.stem, {k: round(v["diff"], 3) for k, v in res.items()})
    (Path(results_dir) / "damage_detection.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
