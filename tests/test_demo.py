"""The function behind the Gradio demo (no web server is started)."""
import numpy as np
import pytest
from matplotlib.figure import Figure

from conftest import needs_checkpoint
from litho import config as C

demo = pytest.importorskip("demo")
PRESET = "Demo clip (Figure 1)"
trained = needs_checkpoint("fno_film_S1", "hotspot_cnn_S1", "opcnet")


def call(source="Preset", preset=PRESET, family=C.FAMILIES[1], seed=1, drawn=None, uploaded=None, dose=1.0, focus=0,
         surrogate=None, apply_opc=False):
    return demo.run(source, preset, family, seed, drawn, uploaded, dose, focus,
                    surrogate or next(iter(demo.SURROGATES)), apply_opc)


def test_presets_are_valid_masks():
    for name, make in demo.PRESETS.items():
        m = np.asarray(make())
        assert m.shape == (C.N, C.N) and m.any() and set(np.unique(m)) <= {0, 1}, name


def test_image_to_mask_handles_both_polarities_and_blank_images():
    img = np.full((256, 256, 3), 255, np.uint8)
    img[100:140, 40:200] = 0                                           # black bar on white paper
    m = demo.image_to_mask(img)
    assert m.shape == (C.N, C.N) and m[60, 60] == 1 and m[10, 10] == 0
    assert np.array_equal(demo.image_to_mask(255 - img), m)            # white bar on black
    assert np.array_equal(demo.image_to_mask(dict(composite=img, background=None, layers=[])), m)
    rgba = np.zeros((256, 256, 4), np.uint8)
    rgba[100:140, 40:200] = (0, 0, 0, 255)                             # strokes on a transparent canvas
    assert np.array_equal(demo.image_to_mask(rgba), m)
    assert demo.image_to_mask(np.full((64, 64), 255, np.uint8)) is None
    assert demo.image_to_mask(None) is None


@trained
def test_run_reproduces_the_figure_1_hotspot():
    fig, text = call(dose=0.95, focus=60, apply_opc=True)
    assert isinstance(fig, Figure) and len(fig.axes) >= 5
    assert "missing" in text and "hotspot" in text and "Learned OPC" in text
    assert "Warnings" not in text                                      # inside the valid range


@trained
def test_run_flags_extrapolation():
    _, text = call(source="Random clip", family=C.FAMILIES[2], seed=3, dose=1.14, focus=110)
    assert "extrapolates" in text and "outside the evaluated range" in text


@trained
def test_run_accepts_an_uploaded_image_and_every_surrogate():
    img = np.full((128, 128), 255, np.uint8)
    img[40:48, 24:104] = 0
    img[64:72, 24:104] = 0
    for label in demo.SURROGATES:
        fig, text = call(source="Upload", uploaded=img, surrogate=label)
        assert isinstance(fig, Figure) and "uploaded mask" in text


@trained
def test_run_reports_an_empty_mask_instead_of_failing():
    fig, text = call(source="Draw", drawn=None)
    assert fig is None and "empty" in text
