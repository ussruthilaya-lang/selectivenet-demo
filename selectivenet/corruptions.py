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


def _blur(x, sigma):
    r = max(1, int(round(3 * sigma)))
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=x.dtype) ** 2) / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    x = torch.nn.functional.pad(x, (r, r, r, r), mode="reflect")
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return torch.nn.functional.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def corrupt(x, kind, level, gen):
    """Corrupt a (B,3,32,32) float batch in [0,1] with a seeded torch.Generator `gen` (reproducible)."""
    if level == 0:
        return x
    if kind == "noise":
        return (x + level * torch.randn(x.shape, generator=gen, dtype=x.dtype)).clamp(0, 1)
    if kind == "blur":
        return _blur(x, float(level))
    if kind == "occlusion":
        s, out, h = int(level), x.clone(), x.shape[-1]
        pos = torch.randint(0, h - s + 1, (x.shape[0], 2), generator=gen)
        for i in range(x.shape[0]):
            out[i, :, pos[i, 0]:pos[i, 0] + s, pos[i, 1]:pos[i, 1] + s] = 0.5
        return out
    raise ValueError(f"unknown corruption {kind!r}")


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
