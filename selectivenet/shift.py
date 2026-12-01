"""
Corruption / distribution-shift experiment.   OWNER: Sruthilaya (Tier 2 extension)   (STATUS: stub, not started)

This is a OFFLINE script (needs checkpoints/ and torch; CPU is fine, GPU is faster). It writes files into
results/, and the demo only LOADS them. Run:  python -m selectivenet.shift --coverage 0.9

Outputs (contract for the demo):
    results/shift.csv      columns: kind, level, err_no_reject, cov_SR, risk_SR, cov_SN, risk_SN
                           (one row per kind x level; thresholds calibrated on CLEAN val data and kept FIXED)
    results/strips.npz     per-image strips: for a handful of chosen test indices x each corruption kind x each level:
                           the corrupted image (uint8), SR kappa, SN g_logit, and accept/reject for both methods.
                           The implementer chooses the exact array layout and documents it in the docstring of load_strips().
Default SelectiveNet: c=0.9. Say which one was used in the README.
"""
from . import corruptions  # noqa: F401
from . import metrics  # noqa: F401


def run_shift_experiment(coverage=0.9, results_dir=None, ckpt_dir=None):
    """Evaluate baseline + SelectiveNet(coverage) across corruptions; write results/shift.csv and results/strips.npz."""
    raise NotImplementedError("Sruthilaya: implement run_shift_experiment (see explainer.ipynb cells 43-44)")


def plot_shift(df):
    """Coverage and selective risk vs severity, one column per corruption kind. Returns a Figure. (cell 43 plot)"""
    raise NotImplementedError("Sruthilaya: implement plot_shift")


def load_strips(path=None):
    """Load results/strips.npz. Document the layout here."""
    raise NotImplementedError("Sruthilaya: implement load_strips")


def plot_strip(strips, index, kind):
    """One test image across severities with both methods' scores + accept/reject titles (cell 44). Returns a Figure."""
    raise NotImplementedError("Sruthilaya: implement plot_strip")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--coverage", type=float, default=0.9)
    args = p.parse_args()
    run_shift_experiment(args.coverage)
