import numpy as np

from selectivenet.data import noisy_labels
from selectivenet.label_noise import drop_sets
from selectivenet.config import tag_for


def test_noisy_labels_exact_count_and_all_different():
    y = np.repeat(np.arange(10), 100)
    y2, fl = noisy_labels(0.1, y)
    assert fl.sum() == 100 and (y2 != y).sum() == 100 and (y2[~fl] == y[~fl]).all()
    assert (noisy_labels(0.1, y)[0] == y2).all()          # same seed -> same flips
    assert (noisy_labels(0.0, y)[0] == y).all()


def test_drop_sets_pick_most_suspect_and_same_size():
    flipped = np.zeros(1000); flipped[:50] = 1
    g = np.where(flipped > 0, -5.0, 5.0) + np.random.RandomState(0).randn(1000) * 0.1
    loss = np.where(flipped > 0, 5.0, 0.1) + np.random.RandomState(1).rand(1000) * 0.1
    d = drop_sets(flipped, g, loss, 50)
    assert all(len(v) == 50 for v in d.values())
    assert flipped[d["g"]].mean() == 1.0 and flipped[d["loss"]].mean() == 1.0 and flipped[d["rand"]].mean() < 0.3


def test_label_noise_tags():
    from selectivenet.config import SEED
    assert tag_for("baseline", variant="ln10", seed=1) == "baseline_ln10_s1"
    assert tag_for("baseline", variant="ln10_dropg", seed=1) == "baseline_ln10_dropg_s1"
    assert tag_for("selectivenet", 0.9, variant="ln10", seed=1) == "selectivenet_c0.9_ln10_s1"
