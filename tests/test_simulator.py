"""Physics checks of the simulator: the same invariants that stage 1 reports, as pass/fail tests."""
import numpy as np
import torch

from litho import config as C, data_gen as data, simulator as sim


def test_source_weights_are_normalized():
    sx, sy, w = sim.source_points()
    assert len(w) == 149
    assert np.isclose(w.sum(), 1.0)
    assert np.all(np.hypot(sx, sy) <= C.SIGMA_OUT + 2 * C.SIGMA_OUT / C.SOURCE_N)


def test_clear_field_intensity_is_one(sim32):
    assert float((sim32.aerial(torch.ones(C.N, C.N)) - 1).abs().max()) < 1e-5


def test_dark_mask_gives_no_light(sim32):
    assert float(sim32.aerial(torch.zeros(C.N, C.N)).abs().max()) == 0.0


def test_image_is_symmetric_in_defocus(sim32, demo_mask):
    m = torch.tensor(demo_mask, dtype=torch.float32)
    assert float((sim32.aerial(m, 60.0) - sim32.aerial(m, -60.0)).abs().max()) < 1e-5


def test_defocus_lowers_contrast(sim32):
    g = torch.tensor(sim.grating_mask(C.ANCHOR_LINE, C.ANCHOR_PITCH))
    contrast = [float(i.max() - i.min()) for i in (sim32.aerial(g, 0.0), sim32.aerial(g, 90.0))]
    assert contrast[1] < contrast[0]


def test_band_limited_grid_matches_numpy_reference(sim32, demo_mask):
    """The 32 x 32 PyTorch image, Fourier-interpolated, equals the 128 x 128 textbook NumPy Abbe image."""
    ref = sim.aerial_image_np(demo_mask.astype(np.float64), 30.0)
    img = sim32.aerial(torch.tensor(demo_mask, dtype=torch.float32), 30.0)[0].numpy()
    assert np.abs(sim.fourier_resample(img, C.N) - ref).max() < 1e-5


def test_batch_equals_single(sim32):
    masks = torch.tensor(np.stack([data.generate(f, 7)[0] for f in range(5)]), dtype=torch.float32)
    batch = sim32.aerial(masks, 45.0)
    for i in range(len(masks)):
        assert torch.allclose(batch[i], sim32.aerial(masks[i], 45.0)[0], atol=1e-6)


def test_socs_full_rank_is_exact_and_truncation_converges(sim32, demo_mask):
    m = torch.tensor(demo_mask, dtype=torch.float32)
    full = sim32.aerial(m, 30.0)
    err = {k: float((sim32.aerial_socs(m, 30.0, k) - full).abs().max()) for k in (4, 24, sim32.n_source)}
    assert err[sim32.n_source] < 1e-4
    assert err[24] < err[4]
    assert err[24] < 0.02


def test_rotation_and_mirror_equivariance(sim32):
    """simulate(rotate(mask)) == rotate(simulate(mask)): the property behind the D4 training augmentation."""
    mask = data.generate(3, 11)[0].astype(np.float32)
    img = sim.fourier_resample(sim32.aerial(torch.tensor(mask), 45.0)[0].numpy(), C.N)
    rot = sim.fourier_resample(sim32.aerial(torch.tensor(np.rot90(mask).copy()), 45.0)[0].numpy(), C.N)
    flip = sim.fourier_resample(sim32.aerial(torch.tensor(mask[:, ::-1].copy()), 45.0)[0].numpy(), C.N)
    assert np.abs(rot - np.rot90(img)).max() < 1e-4
    assert np.abs(flip - img[:, ::-1]).max() < 1e-4


def test_fourier_resample_round_trip(sim32, demo_mask):
    img = sim32.aerial(torch.tensor(demo_mask, dtype=torch.float32), 0.0)[0].numpy()
    up = sim.fourier_resample(img, 256)
    assert up.shape == (256, 256)
    assert np.abs(up[::8, ::8] - img).max() < 1e-5            # sample 0 stays fixed
    assert np.abs(sim.fourier_resample(up, 32) - img).max() < 1e-5


def test_resist_latent_keeps_type_and_mean(sim32, demo_mask):
    img = sim32.aerial(torch.tensor(demo_mask, dtype=torch.float32), 0.0)[0]
    lat_t, lat_np = sim.resist_latent(img, 256), sim.resist_latent(img.numpy(), 256)
    assert isinstance(lat_t, torch.Tensor) and isinstance(lat_np, np.ndarray)
    assert lat_np.shape == (256, 256)
    assert abs(float(lat_np.mean()) - float(img.mean())) < 1e-5   # a blur conserves the dose


def test_cd_1d_on_a_triangle_profile():
    x = np.arange(64)
    profile = np.maximum(0.0, 1.0 - np.abs(x - 32) / 10.0)        # peak 1 at index 32, zero beyond +/-10
    assert abs(sim.cd_1d(profile, 32, 0.5, h=4.0) - 40.0) < 1e-6  # width at half height = 10 samples = 40 nm
    assert sim.cd_1d(profile, 0, 0.5, h=4.0) == 0.0


def test_threshold_anchor_prints_on_size(threshold):
    assert 0.0 < threshold < 1.0
    assert abs(sim.grating_cd(C.ANCHOR_LINE, C.ANCHOR_PITCH) - C.ANCHOR_LINE) < 0.05


def test_higher_dose_prints_wider_lines(threshold):
    cd = [sim.grating_cd(C.ANCHOR_LINE, C.ANCHOR_PITCH, 0.0, d) for d in (0.95, 1.00, 1.05)]
    assert cd[0] < cd[1] < cd[2]
