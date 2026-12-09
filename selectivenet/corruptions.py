"""
Image corruptions.   OWNER: Sruthilaya (Tier 2 extension)

Corruptions act on raw pixels in [0, 1]; normalise with config.MEAN / config.STD afterwards.
Level 0 returns the clean images unchanged.
"""
import torch

from .config import MEAN, STD

SEVERITIES = {"noise":     [0, 0.04, 0.08, 0.12, 0.16, 0.20],   # gaussian noise std
              "blur":      [0, 0.5, 1.0, 1.5, 2.0, 2.5],        # gaussian blur sigma
              "occlusion": [0, 6, 10, 14, 18, 22]}              # side of a grey square (px)
# Never used for training: tests whether corruption training carries over to a new kind of degradation (fog / mist).
HELD_OUT = {"mist": [0, 0.15, 0.30, 0.45, 0.60, 0.75]}          # strength of a pale haze over a slightly blurred image
ALL_SEVERITIES = {**SEVERITIES, **HELD_OUT}


def _blur(x, sigma):
    r = max(1, int(round(3 * sigma)))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=x.dtype, device=x.device) ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    x = torch.nn.functional.pad(x, (r, r, r, r), mode="reflect")
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return torch.nn.functional.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def corrupt(x, kind, level, gen):
    """Corrupt a (B,3,32,32) float batch in [0,1]. With a seeded CPU torch.Generator `gen` the result is reproducible
    (evaluation); with gen=None the batch's own device and the global RNG are used (training augmentation, GPU-friendly)."""
    if level == 0:
        return x
    if kind == "noise":
        noise = torch.randn(x.shape, generator=gen, dtype=x.dtype) if gen is not None else torch.randn_like(x)
        return (x + level * noise.to(x.device)).clamp(0, 1)
    if kind == "blur":
        return _blur(x, float(level))
    if kind == "mist":
        return (1 - level) * _blur(x, 0.8) + level * 0.85
    if kind == "occlusion":
        s, h = int(level), x.shape[-1]
        pos = torch.randint(0, h - s + 1, (x.shape[0], 2), generator=gen).to(x.device)
        idx = torch.arange(h, device=x.device)
        rows = (idx[None] >= pos[:, :1]) & (idx[None] < pos[:, :1] + s)          # (B,h)
        cols = (idx[None] >= pos[:, 1:]) & (idx[None] < pos[:, 1:] + s)
        box = (rows[:, :, None] & cols[:, None, :])[:, None]                      # (B,1,h,h)
        return torch.where(box, torch.full_like(x, 0.5), x)
    raise ValueError(f"unknown corruption {kind!r}")


def corrupt_for_training(x_norm, p_clean=0.5):
    """Training augmentation for the corruption-trained arm. x_norm: normalised batch (any device).
    Each image stays clean with probability p_clean, otherwise gets noise, blur or occlusion (equal chance) at one of the
    non-zero severities used in the evaluation grid. Mist is deliberately never used."""
    m = torch.tensor(MEAN, device=x_norm.device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=x_norm.device).view(1, 3, 1, 1)
    raw = (x_norm * s + m).clamp(0, 1)
    kinds = list(SEVERITIES)
    u = torch.rand(raw.shape[0], device=raw.device)
    out = raw.clone()
    for i, kind in enumerate(kinds):
        lo = p_clean + i * (1 - p_clean) / len(kinds)
        sel = (u >= lo) & (u < lo + (1 - p_clean) / len(kinds))
        if sel.any():
            levels = SEVERITIES[kind][1:]
            level = levels[int(torch.randint(len(levels), (1,)))]
            out[sel] = corrupt(raw[sel], kind, level, None)
    return (out - m) / s


def normalise(x):
    m, s = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)
    return (x - m) / s


def corrupted_batches(raw_test, labels, kind, level, bs=500, seed=0):
    """The whole test set, corrupted + normalised, as a list of (x, y) batches usable by outputs.collect_outputs.
    raw_test: uint8 array (N,32,32,3)."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, len(raw_test), bs):
        x = torch.as_tensor(raw_test[i:i + bs]).permute(0, 3, 1, 2).float() / 255
        out.append((normalise(corrupt(x, kind, level, gen)), torch.as_tensor(labels[i:i + bs])))
    return out
