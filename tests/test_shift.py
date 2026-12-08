"""Corruptions + shift experiment on random data and tiny untrained models (no CIFAR, no GPU)."""
import numpy as np
import torch

from selectivenet import corruptions, shift
from selectivenet.models import SelectiveNet, StandardClassifier
from selectivenet.outputs import collect_outputs


def test_corruptions():
    x = torch.rand(4, 3, 32, 32)
    for kind, levels in corruptions.SEVERITIES.items():
        assert torch.equal(corruptions.corrupt(x, kind, 0, torch.Generator().manual_seed(0)), x)   # level 0 = clean
        a = corruptions.corrupt(x, kind, levels[-1], torch.Generator().manual_seed(1))
        b = corruptions.corrupt(x, kind, levels[-1], torch.Generator().manual_seed(1))
        assert a.shape == x.shape and torch.equal(a, b) and not torch.equal(a, x)                  # reproducible, changes image
        assert a.min() >= 0 and a.max() <= 1
    assert corruptions.corrupt(x, "blur", 2.5, None).var() < x.var()                               # blur smooths


def test_shift_experiment_roundtrip(tmp_path):
    torch.manual_seed(0)
    base, sn = StandardClassifier().eval(), SelectiveNet().eval()
    raw = np.random.RandomState(0).randint(0, 256, (60, 32, 32, 3)).astype(np.uint8)
    labels = np.random.RandomState(1).randint(0, 10, 60)
    predict = lambda batches: (collect_outputs(base, list(batches)), collect_outputs(sn, list(batches)))   # noqa: E731
    sev = {"noise": [0, 0.1], "blur": [0, 1.0], "occlusion": [0, 10]}
    rows, st = shift.evaluate_shift(predict, raw, labels, tau_sr=0.0, tau_sn=-1e9, n_strips=3, severities=sev, bs=30)
    assert len(rows) == 6 and all(r["cov_SR"] == 1 and r["cov_SN"] == 1 for r in rows)            # tau at -inf accepts all
    assert st["img"].shape[:3] == (len(st["ids"]), 3, 2)
    # strip images are exactly what the models were scored on (same random occlusion box / noise)
    from selectivenet.corruptions import corrupted_batches, normalise
    for ki, kind in enumerate(sev):
        for li, level in enumerate(sev[kind]):
            ref = np.concatenate([x.numpy() for x, _ in corrupted_batches(raw, labels, kind, level, bs=30)])[st["ids"]]
            from selectivenet.config import MEAN, STD
            px = (ref * np.array(STD).reshape(1, 3, 1, 1) + np.array(MEAN).reshape(1, 3, 1, 1)).transpose(0, 2, 3, 1)
            assert np.abs(st["img"][:, ki, li].astype(float) - np.clip(px, 0, 1) * 255).max() <= 1.01
    shift.export_web(rows, st, 0.9, tmp_path)
    assert (tmp_path / "shift.json").exists() and (tmp_path / "shift.png").exists()
    assert shift.plot_shift(__import__("pandas").DataFrame(rows)) is not None
