"""Networks, training loop, mask correction, metrics and the committed checkpoints."""
import numpy as np
import pytest
import torch

from conftest import needs_checkpoint
from litho import config as C, data_gen as data, evaluation as evaluate, mask_correction as opc, models, simulator as sim

CUTOFF = 2 * C.NA / C.WAVELENGTH * C.N * C.DX                          # 14.3 cycles per clip


# ----------------------------------------------------------------------------------------------
# Architectures
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cfg", [dict(arch="fno"), dict(arch="unet"), dict(arch="cnn"), dict(arch="gauss"),
                                 dict(arch="unet", cond="channel"), dict(arch="unet", cond="none"),
                                 dict(arch="fno", cond="none"), dict(arch="fno", band_limit=False)])
def test_aerial_models_map_32x32_to_32x32(cfg):
    torch.manual_seed(0)
    model = models.build_model(cfg)
    y = model(torch.rand(3, 1, 32, 32), models.cond_vector([0.0, 45.0, 90.0]))
    assert y.shape == (3, 1, 32, 32) and torch.isfinite(y).all()


@pytest.mark.parametrize("arch", ("fno", "unet"))
def test_resist_models_output_64x64_logits(arch):
    model = models.build_model(dict(arch=arch, target="resist"))
    y = model(torch.rand(2, 1, 32, 32), models.cond_vector([0.0, 60.0], [0.95, 1.05]))
    assert y.shape == (2, 1, 64, 64)


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        models.build_model(dict(arch="transformer"))


@pytest.mark.parametrize("arch", ("fno", "unet", "cnn"))
def test_band_limit_projection_removes_unphysical_frequencies(arch):
    torch.manual_seed(0)
    y = models.build_model(dict(arch=arch))(torch.rand(2, 1, 32, 32), models.cond_vector([0.0, 30.0]))
    k = torch.fft.fftfreq(32, d=1 / 32)
    outside = (k[:, None] ** 2 + k[None, :] ** 2) > CUTOFF ** 2 * (1 + 1e-6)
    assert float(torch.fft.fft2(y.detach())[..., outside].abs().max()) < 1e-3


def test_film_starts_as_identity():
    film = models.FiLM(cond_dim=1, channels=8)
    h = torch.rand(2, 8, 4, 4)
    assert torch.equal(film(h, torch.rand(2, 1)), h)


def test_cond_vector_scaling():
    c = models.cond_vector([-90.0, 45.0], [1.10, 0.90])
    assert torch.allclose(c, torch.tensor([[1.0, 1.0], [0.5, -1.0]]), atol=1e-6)
    assert models.cond_vector([0.0, 90.0]).shape == (2, 1)


def test_hotspot_cnn_and_opcnet_shapes():
    assert models.HotspotCNN()(torch.rand(4, 1, 64, 64)).shape == (4,)
    target = torch.zeros(2, C.N, C.N)
    target[:, 40:60, 40:60] = 1
    logits = opc.OPCNet()(target)
    assert logits.shape == (2, C.N, C.N)


# ----------------------------------------------------------------------------------------------
# Training (a few steps on the tiny dataset: checks that the loop runs and improves, not final accuracy)
# ----------------------------------------------------------------------------------------------
def test_gaussian_baseline_trains(tiny_dataset):
    ds = tiny_dataset
    sp = data.splits(ds)["S1"]
    cfg = dict(arch="gauss", steps=60, lr=0.05, eval_every=20, batch=16)
    model, cfg, info = models.train_surrogate(cfg, ds, sp["train"], sp["val"], log=lambda s: None)
    hist = info["history"]
    assert info["params"] == 4 and len(hist) == 3
    assert info["best_val"] <= hist[0]["val"]
    pred = models.predict(model, cfg, ds.mask_bl[sp["test"]], 30.0)
    assert pred.shape == (len(sp["test"]), 32, 32)


@pytest.mark.parametrize("extra", (dict(), dict(loss="contour"), dict(target="resist"), dict(focus_max=45.0)))
def test_surrogate_training_smoke(tiny_dataset, extra):
    ds = tiny_dataset
    sp = data.splits(ds)["S1"]
    cfg = dict(arch="cnn", steps=4, eval_every=2, batch=8, **extra)
    model, cfg, info = models.train_surrogate(cfg, ds, sp["train"], sp["val"], log=lambda s: None)
    assert np.isfinite(info["best_val"]) and not model.training
    out = models.predict(model, cfg, ds.mask_bl[:5], 15.0, dose=1.05)   # dose is ignored by aerial models
    assert out.shape == ((5, 64, 64) if cfg["target"] == "resist" else (5, 32, 32))


def test_fraction_subsamples_the_training_clips(tiny_dataset):
    ds = tiny_dataset
    sp = data.splits(ds)["S1"]
    _, _, info = models.train_surrogate(dict(arch="gauss", steps=2, eval_every=2, fraction=0.5), ds, sp["train"],
                                        sp["val"], log=lambda s: None)
    assert info["n_train_clips"] == round(0.5 * len(sp["train"]))


# ----------------------------------------------------------------------------------------------
# Mask correction
# ----------------------------------------------------------------------------------------------
def line_target():
    t = np.zeros((C.N, C.N), np.uint8)
    t[40:46, 30:90] = 1
    t[60:66, 30:90] = 1
    return t


def test_rule_opc_zero_bias_is_identity_and_extension_only_moves_line_ends():
    t = line_target()
    assert np.array_equal(opc.rule_opc(t, bias_px=0, end_px=0), t)
    m = opc.rule_opc(t, bias_px=0, end_px=2)
    assert m[40:46, 28:92].all() and m[60:66, 28:92].all()             # both ends extended by 2 px (16 nm)
    assert m.sum() == t.sum() + 2 * 2 * 2 * 6                          # ... and nothing else changed


def test_ilt_lowers_the_litho_loss_and_improves_epe():
    t = line_target()
    litho = opc.LithoModel()
    mask, hist = opc.ilt(t[None].astype(np.float32), litho, iters=30)
    assert mask.shape == (1, C.N, C.N) and mask.dtype == np.uint8
    assert hist[-1] < hist[0]
    before, after = (opc.signoff(t[None], m)[0] for m in (t[None], mask))
    assert after["epe_mean"] < before["epe_mean"]


def test_signoff_reports_every_metric():
    t = line_target()
    row = opc.signoff(t[None], t[None])[0]
    assert {"epe_mean", "epe_p95", "epe_viol", "pv_band_nm2", "pw_defect", "nominal_defect", "fragments",
            "perimeter_um"} <= set(row)
    assert row["fragments"] == 2 and row["pv_band_nm2"] > 0


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def test_basic_metrics():
    a = np.array([[1, 1, 0, 0]], bool)
    b = np.array([[1, 0, 1, 0]], bool)
    assert evaluate.iou(a, b) == pytest.approx(1 / 3)
    assert evaluate.iou(np.zeros(4, bool), np.zeros(4, bool)) == 1.0
    assert evaluate.rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
    d = evaluate.binary_decision([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (2, 1, 1, 4)
    assert d["escape_rate"] == pytest.approx(1 / 3) and d["false_alarm_rate"] == pytest.approx(0.2)


def test_perfect_classifier_scores_one():
    y = np.array([0, 0, 1, 1, 0, 1])
    c = evaluate.classification(y, y.astype(float))
    assert c["pr_auc"] == pytest.approx(1.0) and c["roc_auc"] == pytest.approx(1.0)
    assert c["fa_at_recall99"] == 0.0


def test_depth_of_focus():
    focus = np.arange(-60, 61, 15.0)
    cd = 48.0 - 6.0 * (np.abs(focus) / 45.0) ** 2                      # leaves the +/-10 % band beyond 30 nm
    assert evaluate.depth_of_focus(focus, cd, 48.0) == 60.0


def test_compare_gives_zero_error_for_the_simulator_itself(tiny_dataset):
    ds = tiny_dataset
    idx = np.arange(0, 100, 10)
    recs = evaluate.compare(lambda ii, z: ds.aerial[ii, ds.focus_levels.index(z)], ds, idx, [0, 4],
                            evaluate.sites_for(ds, idx))
    s = evaluate.summarize(recs, ds)
    assert s["overall"]["n"] == 20
    assert s["overall"]["depe_max"] == 0.0 and s["overall"]["iou"] == 1.0 and s["overall"]["rmse"] == 0.0
    assert set(s["by_focus"]) == {"0", "60"} and len(s["by_family"]) == 5


# ----------------------------------------------------------------------------------------------
# Committed checkpoints
# ----------------------------------------------------------------------------------------------
@needs_checkpoint("fno_film_S1", "unet_film_S1", "cnn_S1", "gauss_S1")
def test_trained_surrogates_reproduce_the_simulator(sim32, demo_mask):
    """Loose sanity bounds on a clip outside the dataset - not the reported accuracy (see stage 3)."""
    ref = sim32.aerial(torch.tensor(demo_mask, dtype=torch.float32), 30.0)[0].numpy()
    bl = sim.band_limited_mask(demo_mask[None].astype(np.float32), 32)
    err = {}
    for name in ("fno_film_S1", "unet_film_S1", "cnn_S1", "gauss_S1"):
        model, cfg, info = models.load(name)
        assert not model.training and info["params"] == models.count_params(model)
        err[name] = evaluate.rmse(models.predict(model, cfg, bl, 30.0)[0], ref)
    assert err["fno_film_S1"] < 0.02 and err["unet_film_S1"] < 0.03 and err["cnn_S1"] < 0.03
    assert err["fno_film_S1"] < err["gauss_S1"]


@needs_checkpoint("hotspot_cnn_S1", "opcnet")
def test_hotspot_cnn_and_opcnet_checkpoints_load(demo_mask):
    cnn, cfg, _ = models.load("hotspot_cnn_S1")
    gray = demo_mask.astype(np.float32).reshape(64, 2, 64, 2).mean(axis=(1, 3))
    p = models.predict_hotspot(cnn, gray[None])
    assert cfg["arch"] == "hotspot" and p.shape == (1,) and 0.0 <= float(p[0]) <= 1.0
    net, _, _ = models.load("opcnet")
    m = opc.learned_opc(net, demo_mask[None].astype(np.float32))
    assert m.shape == (1, C.N, C.N) and set(np.unique(m)) <= {0, 1}
    before, after = (opc.signoff(demo_mask[None], x)[0] for x in (demo_mask[None], m))
    assert after["epe_mean"] < before["epe_mean"]
