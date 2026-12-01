"""
End-to-end pipeline checks that need NO dataset download and NO GPU:
train (tiny, random data) -> collect outputs -> save -> load -> export for the web page.
Run: python -m pytest -q
"""
import json

import numpy as np
import pytest
import torch

from selectivenet.losses import compute_selectivenet_loss, compute_standard_loss
from selectivenet.models import SelectiveNet, StandardClassifier
from selectivenet.outputs import collect_outputs, load_all, load_tag, save_results
from selectivenet.train import train_model

CONTRACT_KEYS = {"y", "pred", "err", "sr", "probs"}


def tiny_batches(n_batches=3, bs=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(bs, 3, 32, 32, generator=g), torch.randint(0, 10, (bs,), generator=g)) for _ in range(n_batches)]


def test_train_collect_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    batches = tiny_batches()
    cases = [("baseline", StandardClassifier(), compute_standard_loss, False),
             ("selectivenet_c0.7", SelectiveNet(), lambda m, x, y: compute_selectivenet_loss(m, x, y, 0.7), True)]
    for tag, model, loss_fn, has_g in cases:
        model, history = train_model(model, loss_fn, batches, torch.device("cpu"), epochs=1, desc=tag)
        assert len(history) == 1 and np.isfinite(history[0]["loss"])
        val, test = collect_outputs(model, batches), collect_outputs(model, batches)
        assert CONTRACT_KEYS <= set(test)
        assert ("g_logit" in test) == has_g
        assert test["probs"].shape == (48, 10) and np.allclose(test["probs"].sum(1), 1, atol=1e-5)
        assert np.array_equal(test["err"], (test["pred"] != test["y"]).astype(float))
        save_results(tag, val, test, history, {"tag": tag}, tmp_path)

    res = load_all(tmp_path)
    assert res["baseline"] is not None and list(res["selectivenet"]) == [0.7]
    assert set(res["selectivenet"][0.7]["test"]) >= CONTRACT_KEYS | {"g_logit", "g"}
    assert load_tag("baseline", tmp_path)["meta"]["tag"] == "baseline"


def test_selectivenet_loss_penalises_low_coverage():
    """If coverage is far below the target the loss must be larger than if it is on target (penalty term)."""
    torch.manual_seed(0)
    x, y = torch.randn(32, 3, 32, 32), torch.randint(0, 10, (32,))
    model = SelectiveNet()
    _, low = compute_selectivenet_loss(model, x, y, c=0.01)
    loss_hi_target, _ = compute_selectivenet_loss(model, x, y, c=0.99)
    loss_lo_target, _ = compute_selectivenet_loss(model, x, y, c=0.01)
    assert low["coverage"] > 0.01 and loss_hi_target.item() > loss_lo_target.item()


def test_mock_matches_results_contract_and_exports(tmp_path):
    pytest.importorskip("PIL")
    from selectivenet.export_web import COLS, build, make_mock, placeholder_images, write_mock_results

    labels = np.random.RandomState(0).randint(0, 10, 10000)
    res = make_mock(labels)

    # mock results must be readable by the SAME loader that real results use (so Reina can develop against it)
    write_mock_results(res, tmp_path / "results-mock")
    loaded = load_all(tmp_path / "results-mock")
    assert loaded["baseline"] is not None and sorted(loaded["selectivenet"]) == [0.7, 0.8, 0.9]
    assert "g_logit" not in loaded["baseline"]["test"] and "g_logit" in loaded["selectivenet"][0.8]["test"]

    out = tmp_path / "web"
    build(res, placeholder_images(10000), labels, ["c%d" % i for i in range(10)], out_dir=out, mock=True)
    data = json.loads((out / "results.json").read_text())
    assert data["mock"] is True and len(data["y"]) == 10000 and len(data["sample"]) == COLS * 30
    assert len(data["baseline"]["probs"]) == len(data["sample"]) and "test_g" not in data["baseline"]
    for k, m in data["selectivenet"].items():
        assert len(m["test_g"]) == 10000 and len(m["val_g"]) == 5000 and len(m["probs"]) == len(data["sample"])
    assert (out / "images.png").exists()
