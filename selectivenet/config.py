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
SPLIT_SEED = 0           # fixed train/calibration split -> MUST be identical for all teammates
VAL_SIZE = 5000          # calibration images (labels never used for thresholds)
EPOCHS = 40              # the paper uses 300; we use far fewer
LAMBDA = 32.0            # coverage-penalty weight (paper)
ALPHA = 0.5              # selective vs auxiliary loss weight (paper)
TARGET_COVERAGES = [0.7, 0.8, 0.9]

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def tag_for(model: str, coverage: Optional[float] = None, variant: str = "", seed: int = SEED) -> str:
    """Name used for checkpoint / results folders: 'baseline' or 'selectivenet_c0.7'.
    variant ('corr' = trained on corrupted images, 'noaux' = no helper head) and a non-default seed are appended,
    e.g. 'selectivenet_c0.9_corr_s1', so a study run never overwrites a main run."""
    base = "baseline" if model == "baseline" else f"selectivenet_c{coverage}"
    return base + (f"_{variant}" if variant else "") + ("" if seed == SEED else f"_s{seed}")
