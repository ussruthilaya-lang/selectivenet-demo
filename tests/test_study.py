"""Study pieces on tiny random data: training-time corruption, tags, rescue rule, runner + analysis round trip (no CIFAR, no GPU)."""
import numpy as np
import torch

from selectivenet import corruptions, study_analysis as sa
from selectivenet.config import tag_for
from selectivenet.corruptions import ALL_SEVERITIES, normalise


def test_tags_never_clash():
    assert tag_for("baseline") == "baseline" and tag_for("selectivenet", 0.9) == "selectivenet_c0.9"
    assert tag_for("selectivenet", 0.9, variant="corr", seed=1) == "selectivenet_c0.9_corr_s1"
    assert tag_for("selectivenet", 0.9, variant="noaux", seed=1) == "selectivenet_c0.9_noaux_s1"
    assert tag_for("baseline", variant="corr", seed=1) == "baseline_corr_s1"


def test_mist_is_held_out_and_corrupt_for_training_ignores_it():
    assert "mist" in ALL_SEVERITIES and "mist" not in corruptions.SEVERITIES
    x = torch.rand(8, 3, 32, 32)
    assert corruptions.corrupt(x, "mist", 0.75, None).min() > 0.05          # haze lifts the blacks
    torch.manual_seed(0)
    xn = normalise(torch.rand(400, 3, 32, 32))
    y = corruptions.corrupt_for_training(xn, p_clean=0.5)
    changed = ((y - xn).abs().amax(dim=(1, 2, 3)) > 1e-5).float().mean().item()
    assert y.shape == xn.shape and 0.35 < changed < 0.65                     # about half stay clean


def test_rescue_and_matched_coverage():
    acc_sn, acc_b = np.array([1, 0, 0, 0], bool), np.array([1, 1, 1, 0], bool)
    pred_sn, pred_b = np.array([1, 2, 3, 4]), np.array([1, 2, 9, 4])
    assert sa.rescue_accept(acc_sn, acc_b, pred_sn, pred_b).tolist() == [True, True, False, False]   # row 2: agree + baseline sure
    err, score = np.array([0., 1., 0., 1.]), np.array([0.9, 0.2, 0.8, 0.1])
    assert sa.risk_at_coverage(score, err, 0.5) == 0.0 and sa.risk_at_coverage(score, err, 1.0) == 0.5


def test_runner_and_analysis_roundtrip(tmp_path, monkeypatch):
    from selectivenet import study
    n = 40
    monkeypatch.setattr("selectivenet.data.load_test_images",
                        lambda: (np.random.RandomState(0).randint(0, 256, (n, 32, 32, 3)).astype(np.uint8), np.random.RandomState(1).randint(0, 10, n), None))
    from selectivenet.models import SelectiveNet, StandardClassifier
    from selectivenet.outputs import save_results
    ck, rd = tmp_path / "ck", tmp_path / "res"; ck.mkdir()
    fake_val = {"sr": np.linspace(0.1, 1, 50), "g_logit": np.linspace(-3, 3, 50)}
    for tag, net in (("baseline", StandardClassifier()), ("selectivenet_c0.9", SelectiveNet())):
        torch.save(net.state_dict(), ck / f"{tag}.pt")
        save_results(tag, fake_val, fake_val, [], {}, rd)
    assert study.discover_tags(rd, ck) == ["baseline", "selectivenet_c0.9"]
    study.run_study(["baseline", "selectivenet_c0.9"], 0.9, rd, ck, bs=20)
    rows = sa.analyse(sa.load_study(rd / "study"))
    n_cond = len(study.conditions())
    assert n_cond == 1 + 3 * 5 + 5 and len(rows) == n_cond * 4                # SR + SN + SR_on_f + Rescue
    key = lambda r: (r["kind"], r["level"])   # noqa: E731
    sn_cov = {key(r): r["coverage"] for r in rows if r["method"] == "SN"}
    assert all(r["coverage"] >= sn_cov[key(r)] for r in rows if r["method"] == "Rescue")   # rescue only ever adds answers
    sa.write_csv(rows, tmp_path / "s.csv"); assert (tmp_path / "s.csv").exists()
    assert {r["kind"] for r in sa.summary(rows)} == {"clean", "noise", "blur", "occlusion", "mist"}


def test_long_runs_get_their_own_arm():
    assert tag_for("baseline", variant="ep300", seed=1) == "baseline_ep300_s1"
    assert sa.split_tag("selectivenet_c0.9_ep300_s1") == ("selectivenet_c0.9", "_ep300_s1")
    d = {"y": np.zeros(4, int), "kinds": np.array(["clean", "noise"]), "levels": np.array([0.0, 0.1]), "coverage": 0.9,
         "pred": np.zeros((2, 4), np.int8), "sr": np.ones((2, 4), np.float32), "tau_sr": 0.5, "tau_g": 0.0,
         "g_logit": np.ones((2, 4), np.float32)}
    rows = sa.analyse({"baseline_ep300_s1": d, "selectivenet_c0.9_ep300_s1": d, "baseline_s1": d, "selectivenet_c0.9_s1": d})
    assert {r["arm"] for r in rows} == {"long-trained", "clean-trained"}
    assert any(r["arm"] == "long-trained" and r["method"] == "Rescue" for r in rows)       # the pair is matched within the long arm


def test_helper_weight_tags_unify_both_experiments():
    assert tag_for("selectivenet", 0.9, alpha=1.0, seed=1) == "selectivenet_c0.9_noaux_s1"          # the study's no-helper run keeps its name
    assert tag_for("selectivenet", 0.8, alpha=0.25) == "selectivenet_c0.8_a0.25"                    # Reina's sweep
    assert tag_for("selectivenet", 0.8, alpha=0.5) == "selectivenet_c0.8"                           # the paper's value is the main run
    assert tag_for("baseline", alpha=1.0) == "baseline"
    assert sa.split_tag("selectivenet_c0.9_a0.25")[1] == "_a0.25"
    d = {"y": np.zeros(4, int), "kinds": np.array(["clean"]), "levels": np.array([0.0]), "coverage": 0.9, "pred": np.zeros((1, 4), np.int8),
         "sr": np.ones((1, 4), np.float32), "tau_sr": 0.5, "tau_g": 0.0, "g_logit": np.ones((1, 4), np.float32)}
    assert {r["arm"] for r in sa.analyse({"selectivenet_c0.9_a0.25": d})} == {"helper-weight"}      # never mixed into the clean-trained arm
