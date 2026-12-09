"""Training losses.  L = alpha * [ r_hat + lam * max(0, c - phi_hat)^2 ] + (1 - alpha) * L_h"""
import torch
import torch.nn.functional as F

from .config import ALPHA, LAMBDA


def compute_selectivenet_loss(model, x, y, c, lam=LAMBDA, alpha=ALPHA):
    """Forward pass + SelectiveNet loss. Returns (loss, {'sel_risk', 'coverage'})."""
    out = model(x)
    ce = F.cross_entropy(out["f"], y, reduction="none")
    coverage = out["g"].mean()
    selective_risk = (ce * out["g"]).mean() / coverage
    penalty = lam * torch.clamp(c - coverage, min=0.0) ** 2
    aux_loss = F.cross_entropy(out["h"], y)
    loss = alpha * (selective_risk + penalty) + (1 - alpha) * aux_loss
    return loss, {"sel_risk": selective_risk.item(), "coverage": coverage.item(), "aux_loss": aux_loss.item()}


def compute_standard_loss(model, x, y):
    """Forward pass + plain cross-entropy (Softmax Response baseline)."""
    out = model(x)
    return F.cross_entropy(out["f"], y), {}
