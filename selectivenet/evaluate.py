"""
Evaluation tables.   OWNERS: Reina (comparison_table), Divya (calibration_table, trained_vs_calibrated_matrix)   (STATUS: stub)

Input is always the dict from `selectivenet.outputs.load_all()`:

    res = {'baseline': {'val': {...}, 'test': {...}, ...},
           'selectivenet': {0.7: {...}, 0.8: {...}, 0.9: {...}}}     # missing models are simply absent

Port from explainer.ipynb: cells 30 (calibration check), 35 (comparison table), 39 (trained-vs-calibrated matrix).
Use selectivenet.metrics for the maths. Every comparison is at the SAME calibrated coverage.
"""
import pandas as pd  # noqa: F401  (used by implementations)

from . import metrics  # noqa: F401


def comparison_table(res, n_boot=1000):
    """
    One row per trained SelectiveNet target coverage c, thresholds calibrated on val and applied to test.

    Columns (match explainer.ipynb cell 35):
        'coverage c', 'SR risk %', 'SelectiveNet (g) risk %', 'relative improvement %',
        'SR - SN, 95% CI (points)', 'SR on SelectiveNet f risk %'
    The 3rd method (SR on SelectiveNet's f) separates "better selector g" from "better representation".

    Returns:
        pandas.DataFrame, rounded to 2 decimals.
    """
    raise NotImplementedError("Reina: implement comparison_table (see explainer.ipynb cell 35)")


def calibration_table(res):
    """OWNER: Divya.
    
    Test coverage before/after calibration (explainer.ipynb cell 30):
    'target c', 'SelectiveNet, g >= 0.5', 'SelectiveNet, calibrated', 'Softmax Response, calibrated'.
    """
    raise NotImplementedError("Divya: implement calibration_table (see explainer.ipynb cell 30)")


def trained_vs_calibrated_matrix(res):
    """OWNER: Divya. Rows = coverage trained for, columns = coverage calibrated to, entries = test selective risk % (cell 39)."""
    raise NotImplementedError("Divya: implement trained_vs_calibrated_matrix (see explainer.ipynb cell 39)")
