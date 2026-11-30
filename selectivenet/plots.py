"""
Static figures.   OWNER: Reina   (STATUS: stub, not started)

Both functions take `res` from `selectivenet.outputs.load_all()` and return a matplotlib Figure
(do NOT call plt.show() inside; the notebook does that). They must work with whatever subset of
models is present, and must not need torch or a GPU.
"""
import matplotlib.pyplot as plt  # noqa: F401

from . import metrics  # noqa: F401


def plot_risk_coverage(res, xlim=(0.5, 1.0)):
    """
    Risk-coverage curves on the test set: Softmax Response (black) + one curve per SelectiveNet,
    with a dot at each model's own target coverage (calibrated threshold from val).
    Legend shows AURC. Port from explainer.ipynb cell 37.
    """
    raise NotImplementedError("Reina: implement plot_risk_coverage (see explainer.ipynb cell 37)")


def difficult_examples_grid(res, test_images, classes, c=0.8, n_show=8, seed=0):
    """
    Grid of difficult examples at coverage c (SelectiveNet trained for c, SR calibrated to c):
        row 1: accepted by SelectiveNet only     row 2: accepted by SR only
        row 3: rejected by both                  row 4: accepted by both but still a mistake
    Each image titled with true label, both predictions (check/cross), g(x) and kappa(x).
    Port from the image-grid half of explainer.ipynb cell 41.
    """
    raise NotImplementedError("Reina: implement difficult_examples_grid (see explainer.ipynb cell 41)")
