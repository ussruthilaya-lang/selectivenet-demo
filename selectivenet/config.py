"""Shared constants. Everyone uses the same values so results are comparable."""
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CKPT_DIR = ROOT / "checkpoints"

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

SEED = 42                # training seed (same for everyone)
NOISE_SEED = 1234        # which training labels get flipped in the label-noise experiment (fixed, so everyone flips the same ones)
SPLIT_SEED = 0           # fixed train/calibration split -> MUST be identical for all teammates
VAL_SIZE = 5000          # calibration images (labels never used for thresholds)
EPOCHS = 40              # the paper uses 300; we use far fewer
LAMBDA = 32.0            # coverage-penalty weight (paper)
ALPHA = 0.5              # selective vs auxiliary loss weight (paper)
TARGET_COVERAGES = [0.7, 0.8, 0.9]

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def alpha_variant(alpha: Optional[float]) -> str:
    """Tag part for the helper-head weight: '' for the paper's value, 'noaux' for 1.0 (helper head switched off), else 'a<alpha>'."""
    if alpha is None or alpha == ALPHA:
        return ""
    return "noaux" if alpha == 1.0 else f"a{alpha}"


def tag_for(model: str, coverage: Optional[float] = None, variant: str = "", seed: int = SEED, alpha: Optional[float] = None) -> str:
    """Name used for checkpoint / results folders: 'baseline' or 'selectivenet_c0.7'.
    variant ('corr' = trained on corrupted images, 'ep300' = non-default epochs), the helper-head weight (alpha: 'noaux' for 1.0,
    'a0.25' for other values; selectivenet only) and a non-default seed are appended, e.g. 'selectivenet_c0.9_corr_s1',
    so an experiment never overwrites a main run."""
    base = "baseline" if model == "baseline" else f"selectivenet_c{coverage}"
    parts = [v for v in (variant, alpha_variant(alpha) if model != "baseline" else "") if v]
    return base + "".join(f"_{v}" for v in parts) + ("" if seed == SEED else f"_s{seed}")


# The main 40-epoch runs that every headline number and the demo use: Reina's baseline and SelectiveNets (c=0.8 is hers too), see results/README.md.
MAIN_TAGS = {"baseline": "baseline_srerun", 0.7: "selectivenet_c0.7_reina", 0.8: "selectivenet_c0.8", 0.9: "selectivenet_c0.9_reina"}
