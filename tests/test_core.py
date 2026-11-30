"""Fast CPU tests: python -m pytest -q"""
import numpy as np
import torch

from selectivenet.losses import compute_selectivenet_loss, compute_standard_loss
from selectivenet.metrics import (aurc, calibrate_threshold, risk_coverage_curve, selective_metrics)
from selectivenet.models import SelectiveNet, StandardClassifier


def test_models_forward_shapes():
    out = SelectiveNet().eval()(torch.randn(4, 3, 32, 32))
    assert out["f"].shape == (4, 10) and out["h"].shape == (4, 10)
    assert out["g"].shape == (4,) and out["g_logit"].shape == (4,) and out["rep"].shape == (4, 512)
    assert StandardClassifier().eval()(torch.randn(4, 3, 32, 32))["f"].shape == (4, 10)


def test_losses_run_and_backprop():
    x, y = torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,))
    for model, fn in [(SelectiveNet(), lambda m: compute_selectivenet_loss(m, x, y, 0.8)),
                      (StandardClassifier(), lambda m: compute_standard_loss(m, x, y))]:
        loss, _ = fn(model)
        loss.backward()
        assert torch.isfinite(loss)


def test_selection_gradient_matches_closed_form():
    """d L_(f,g) / d g_k = (1/m) [ (l_k - r)/phi - 2 lam (c - phi)_+ ]   (explainer.ipynb Step 3)."""
    torch.manual_seed(0)
    m, c, lam = 6, 0.8, 32.0
    ell = torch.rand(m) * 2.0
    g = torch.rand(m).requires_grad_()
    phi = g.mean()
    r = (ell * g).mean() / phi
    (r + lam * torch.clamp(c - phi, min=0) ** 2).backward()
    closed = ((ell - r) / phi - 2 * lam * max(c - phi.item(), 0.0)) / m
    assert torch.allclose(g.grad, closed.detach(), atol=1e-6)


def test_coverage_and_selective_risk_by_hand():
    err = np.array([0, 0, 1, 0, 1, 0, 0, 1], dtype=float)
    accept_scores = np.array([1, 1, 0, 1, 1, 1, 0, 0], dtype=float)
    cov, risk, _ = selective_metrics(accept_scores, err, 0.5)
    assert cov == 5 / 8 and abs(risk - 0.2) < 1e-12


def test_rc_curve_by_hand():
    scores = np.array([0.95, 0.90, 0.80, 0.70, 0.60, 0.50])
    err = np.array([0, 0, 1, 0, 1, 1], dtype=float)
    cov, risk = risk_coverage_curve(scores, err)
    assert np.allclose(risk, [0, 0, 1 / 3, 1 / 4, 2 / 5, 3 / 6])
    assert aurc(1 - err, err) < aurc(scores, err)   # perfect ranking is no worse


def test_calibration_hits_target():
    s = np.array([0.15, 0.92, 0.40, 0.81, 0.33, 0.97, 0.66, 0.58, 0.88, 0.71])
    tau = calibrate_threshold(s, 0.7)
    assert (s >= tau).sum() == 7
