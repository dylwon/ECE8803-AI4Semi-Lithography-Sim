"""Layout generator, defect / EPE labels, layout features, dataset build and splits."""
import numpy as np
import pytest

from litho import config as C, data_gen as data

M = C.MARGIN_PX


# ----------------------------------------------------------------------------------------------
# Layout generator
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", range(len(C.FAMILIES)))
def test_generator_is_deterministic_and_respects_the_margin(family):
    for seed in range(20):
        mask, params = data.generate(family, seed)
        again, _ = data.generate(family, seed)
        assert mask.shape == (C.N, C.N) and mask.dtype == np.uint8
        assert set(np.unique(mask)) <= {0, 1} and mask.any()
        assert np.array_equal(mask, again)
        assert not (mask[:M].any() or mask[-M:].any() or mask[:, :M].any() or mask[:, -M:].any())
        assert isinstance(params, dict)


def test_seeds_give_different_clips():
    assert not np.array_equal(data.generate(4, 0)[0], data.generate(4, 1)[0])


# ----------------------------------------------------------------------------------------------
# Topological defect rule
# ----------------------------------------------------------------------------------------------
def two_lines():
    t = np.zeros((C.N, C.N), np.uint8)
    t[40:46, 20:100] = 1
    t[60:66, 20:100] = 1
    return t


def flags(target, printed):
    return dict(zip(data.DEFECTS, data.defects(target, printed)))


def test_perfect_print_has_no_defect():
    t = two_lines()
    assert not any(flags(t, t.astype(bool)).values())


def test_bridge():
    t = two_lines()
    p = t.astype(bool)
    p[46:60, 50:56] = True                       # a printed neck joins the two lines
    assert flags(t, p) == dict(bridge=True, **{"break": False}, missing=False, extra=False)


def test_break():
    t = two_lines()
    p = t.astype(bool)
    p[40:46, 55:65] = False                      # the first line prints in two pieces
    assert flags(t, p) == dict(bridge=False, **{"break": True}, missing=False, extra=False)


def test_missing():
    t = two_lines()
    p = t.astype(bool)
    p[60:66] = False                             # the second line does not print at all
    assert flags(t, p) == dict(bridge=False, **{"break": False}, missing=True, extra=False)


def test_extra():
    t = two_lines()
    p = t.astype(bool)
    p[100:104, 60:64] = True                     # side lobe far from any target polygon
    assert flags(t, p) == dict(bridge=False, **{"break": False}, missing=False, extra=True)


def test_demo_layout_is_a_process_window_hotspot(sim32, threshold, demo_mask):
    """Figure 1 of the report: clean at nominal, the isolated line goes missing at dose 0.95 / focus 60 nm."""
    import torch
    m = torch.tensor(demo_mask, dtype=torch.float32)
    aerial = np.stack([sim32.aerial(m, z)[0].numpy() for z in C.PW_FOCUS])
    f = data.pw_defects(demo_mask, aerial, threshold)
    assert f.shape == (len(C.PW_FOCUS), len(C.PW_DOSES), len(data.DEFECTS))
    assert not f[C.PW_FOCUS.index(0.0), C.PW_DOSES.index(1.0)].any()
    corner = dict(zip(data.DEFECTS, f[C.PW_FOCUS.index(60.0), C.PW_DOSES.index(0.95)]))
    assert corner["missing"]


# ----------------------------------------------------------------------------------------------
# Edge sites and EPE
# ----------------------------------------------------------------------------------------------
def rectangle(y0=40, y1=80, x0=30, x1=90):
    t = np.zeros((C.N, C.N), np.uint8)
    t[y0:y1, x0:x1] = 1
    return t, (y0, y1, x0, x1)


def test_edge_samples_lie_on_the_edges_with_outward_normals():
    t, (y0, y1, x0, x1) = rectangle()
    s = data.edge_samples(t)
    assert len(s["y"]) == 2 * (y1 - y0) // 2 + 2 * (x1 - x0) // 2      # one site every 2 px along the perimeter
    assert np.all(np.abs(s["ny"]) + np.abs(s["nx"]) == 1)
    cy, cx = (y0 + y1 - 1) / 2, (x0 + x1 - 1) / 2
    inside_y, inside_x = s["y"] - 0.5 * s["ny"], s["x"] - 0.5 * s["nx"]
    outside_y, outside_x = s["y"] + 0.5 * s["ny"], s["x"] + 0.5 * s["nx"]
    assert np.all(t[inside_y.astype(int), inside_x.astype(int)] == 1)
    assert np.all(t[outside_y.astype(int), outside_x.astype(int)] == 0)
    assert np.all((s["y"] - cy) * s["ny"] + (s["x"] - cx) * s["nx"] > 0)
    assert set(np.unique(s["kind"])) == {0.0, 2.0}                     # long edges: side sites + corner sites


def test_short_edges_are_line_ends():
    t, _ = rectangle(40, 46, 30, 90)                                   # 48 nm wide line: its two ends are 6 px
    s = data.edge_samples(t)
    ends = s["nx"] != 0
    assert np.all(s["kind"][ends & (s["kind"] != 2)] == 1)


@pytest.mark.parametrize("bias_nm", (-6.0, 0.0, 4.0, 10.0))
def test_epe_measures_a_known_edge_shift(bias_nm):
    """A latent image whose threshold contour is the target rectangle grown by `bias_nm` gives EPE = bias_nm."""
    t, (y0, y1, x0, x1) = rectangle()
    b = bias_nm / C.DX
    p = np.arange(2 * C.N) / 2.0                                       # 4 nm grid in mask-pixel coordinates
    py, px = np.meshgrid(p, p, indexing="ij")
    dist = np.minimum(np.minimum(py - (y0 - 0.5 - b), (y1 - 0.5 + b) - py),
                      np.minimum(px - (x0 - 0.5 - b), (x1 - 0.5 + b) - px))    # > 0 inside the grown rectangle
    th = 0.25
    latent = th + 0.02 * dist
    s = data.edge_samples(t)
    e = data.epe(latent, s, dose=1.0, threshold=th)
    side = s["kind"] == 0
    assert np.abs(e[side] - bias_nm).max() < 0.1


def test_epe_saturates_when_nothing_prints():
    t, _ = rectangle()
    s = data.edge_samples(t)
    e = data.epe(np.zeros((2 * C.N, 2 * C.N)), s, dose=1.0, threshold=0.25)
    assert np.all(e == -40.0)


# ----------------------------------------------------------------------------------------------
# Layout features and the DRC rule
# ----------------------------------------------------------------------------------------------
def test_layout_features_of_two_lines():
    f = dict(zip(data.FEATURES, data.layout_features(two_lines())))
    assert f["min_width_nm"] == 6 * C.DX
    assert f["min_space_nm"] == 14 * C.DX
    assert f["min_area_nm2"] == 6 * 80 * C.DX ** 2
    assert f["n_polygons"] == 2 and f["n_corners"] == 8 and f["n_line_ends"] == 4
    assert np.isclose(f["density"], 2 * 6 * 80 / C.N ** 2)


def test_drc_rule_flags_small_features():
    F = np.array([[40.0, 200.0, 1e5], [120.0, 200.0, 1e5]])           # narrow line, wide line
    score = data.DRCRule(w=48.0, s=48.0, a=64.0 ** 2).score(F)
    assert score[0] >= 1 > score[1]


# ----------------------------------------------------------------------------------------------
# Dataset build, loading and splits
# ----------------------------------------------------------------------------------------------
def test_missing_dataset_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="1_prepare_data.py"):
        data.Dataset(tmp_path / "nope.npz")


def test_dataset_round_trip(tiny_dataset, sim32):
    import torch
    ds = tiny_dataset
    assert len(ds) == 100
    assert ds.masks.shape == (100, C.N, C.N) and ds.aerial.shape == (100, len(C.FOCUS_LEVELS), 32, 32)
    assert ds.defects.shape == (100, len(C.PW_FOCUS), len(C.PW_DOSES), len(data.DEFECTS))
    assert ds.focus_levels == C.FOCUS_LEVELS
    assert np.bincount(ds.family).tolist() == [20] * 5
    for i in (0, 37, 99):                                              # stored clips are reproducible from (family, seed)
        assert np.array_equal(ds.masks[i], data.generate(int(ds.family[i]), int(ds.seed[i]))[0])
    live = sim32.aerial(torch.tensor(ds.masks[5], dtype=torch.float32), ds.focus_levels[3])[0].numpy()
    assert np.abs(live - ds.aerial[5, 3]).max() < 2e-3                 # float16 storage
    assert ds.mask_bl.shape == (100, 32, 32) and ds.mask_gray(np.arange(4)).shape == (4, 64, 64)


def test_splits_are_grouped_by_clip_and_leak_free(tiny_dataset):
    ds = tiny_dataset
    sp = data.splits(ds)
    s1 = sp["S1"]
    assert sorted(np.concatenate([s1["train"], s1["val"], s1["test"]]).tolist()) == list(range(len(ds)))
    assert set(np.unique(ds.family[sp["S2"]["train"]])) == {0, 1, 3}
    assert set(np.unique(ds.family[sp["S2"]["test"]])) == {2, 4}
    assert len(sp["S2c"]["train"]) == len(sp["S2"]["train"])
    assert set(sp["S2c"]["train"]) <= set(s1["train"])
    for name, rep in data.leakage_report(ds, sp).items():
        assert rep["index_overlap"] == 0 and rep["mask_hash_overlap"] == 0, name
    again = data.splits(ds)
    assert all(np.array_equal(sp[k][p], again[k][p]) for k in sp for p in sp[k])


def test_pick_per_family(tiny_dataset):
    ds = tiny_dataset
    idx = data.pick_per_family(np.arange(len(ds)), ds.family, 3, seed=0)
    assert np.bincount(ds.family[idx]).tolist() == [3] * 5
    assert np.all(np.diff(idx) > 0)
