"""
Image corruptions.   OWNER: Sruthilaya (Tier 2 extension)   (STATUS: stub, not started)

Port from explainer.ipynb cell 43. Corruptions act on raw pixels in [0, 1]; normalise with
config.MEAN / config.STD afterwards. Level 0 must return the clean images unchanged.
"""
import torch  # noqa: F401

SEVERITIES = {"noise":     [0, 0.04, 0.08, 0.12, 0.16, 0.20],   # gaussian noise std
              "blur":      [0, 0.5, 1.0, 1.5, 2.0, 2.5],        # gaussian blur sigma
              "occlusion": [0, 6, 10, 14, 18, 22]}              # side of a grey square (px)


def corrupt(x, kind, level, gen):
    """Corrupt a (B,3,32,32) float batch in [0,1] with a seeded torch.Generator `gen` (reproducible)."""
    raise NotImplementedError("Sruthilaya: implement corrupt (see explainer.ipynb cell 43)")


def corrupted_batches(raw_test, labels, kind, level, bs=500):
    """The whole test set, corrupted + normalised, as a list of (x, y) batches usable by outputs.collect_outputs."""
    raise NotImplementedError("Sruthilaya: implement corrupted_batches (see explainer.ipynb cell 43)")
