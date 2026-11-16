"""Gradio demo - compare a neural surrogate with the physics simulator on one layout clip.

Pick a preset, generate a random clip of any family, or draw / upload a mask; set dose and focus. The page shows
the printed contours of the simulator and of the surrogate, their agreement in nm, the single-clip runtime, the
process-window hotspot verdicts (simulator, surrogate + rule, CNN) and, optionally, the learned-OPC mask signed
off by the simulator. Only the committed checkpoints in results/2_train/checkpoints are needed (no dataset).

Usage:  python demo/demo.py            # local server
        python demo/demo.py --share    # temporary public gradio.live link
`run(...)` is the function behind the button; the notebook calls it directly (no server needed).
"""
import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402  (no pyplot: figures are built off-screen, thread-safe)
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

from litho import config as C, data_gen as data, evaluation as evaluate, mask_correction as opc, models  # noqa: E402
from litho import plotting as viz, simulator as sim  # noqa: E402

SOURCES = ("Preset", "Random clip", "Draw", "Upload")
PRESETS = {     # name -> function returning a (128, 128) uint8 mask
    "Demo clip (Figure 1)": data.demo_layout,
    "Anchor grating, 48 nm lines / 128 nm pitch": lambda: sim.grating_mask(C.ANCHOR_LINE, C.ANCHOR_PITCH).astype(np.uint8),
    "Line ends (F2, seed 4000)": lambda: data.generate(1, 4000)[0],
    "Contacts (F3, seed 4000)": lambda: data.generate(2, 4000)[0],
    "Bends (F4, seed 4000)": lambda: data.generate(3, 4000)[0],
}
_RUNS = {"FNO-FiLM (headline model)": "fno_film_S1", "U-Net-FiLM": "unet_film_S1", "B2 small CNN (baseline)": "cnn_S1",
         "B1 Gaussian (baseline)": "gauss_S1"}
SURROGATES = {label: run for label, run in _RUNS.items() if (C.CKPT_DIR / f"{run}.pt").exists()}
DOSE_SLIDER, FOCUS_SLIDER = (0.85, 1.15), (0.0, 120.0)      # wider than the valid range, to show extrapolation
MIN_FEATURE_NM = 40.0
RANGE_NOTE = (f"**Valid range.** Dark-field Manhattan features of at least {MIN_FEATURE_NM:.0f} nm on the 8 nm grid, "
              f"inside a {C.N * C.DX / 1000:.3f} um periodic clip; dose {C.DOSE_MIN:.2f}-{C.DOSE_MAX:.2f}; "
              f"|focus| <= {C.FOCUS_MAX:.0f} nm (the range the surrogates were trained on). The sliders go further on "
              "purpose: outside this range the page flags the result as extrapolation.")


# ==============================================================================================
# Cached models
# ==============================================================================================
@functools.lru_cache(maxsize=1)
def simulator():
    return sim.Simulator(n_out=32)


@functools.lru_cache(maxsize=8)
def load(run):
    """(model, cfg) of a checkpoint, or None when the file is missing."""
    if not (C.CKPT_DIR / f"{run}.pt").exists():
        return None
    model, cfg, _ = models.load(run)
    return model, cfg


@functools.lru_cache(maxsize=1)
def cnn_threshold():
    """Operating point of the hotspot CNN chosen on validation data in stage 3 (0.5 if stage 3 was not run)."""
    p = C.EVAL_DIR / "hotspots.json"
    if p.exists():
        return float(json.loads(p.read_text())["S1"]["cnn"]["threshold"])
    return 0.5


# ==============================================================================================
# Input -> mask
# ==============================================================================================
def image_to_mask(img):
    """Any drawn / uploaded image -> (128, 128) uint8 mask, or None if the image is blank.

    The image is converted to gray, area-resampled to the 8 nm mask grid and thresholded halfway between its
    darkest and brightest value. Features are taken to be the minority colour (a dark-field mask is mostly
    opaque), so black-on-white and white-on-black drawings both work.
    """
    if isinstance(img, dict):                       # gr.ImageEditor value
        img = img.get("composite") if img.get("composite") is not None else img.get("background")
    if img is None:
        return None
    a = np.asarray(img)
    if a.ndim < 2 or a.size == 0:
        return None
    scale = 255.0 if a.dtype == np.uint8 else max(float(a.max()), 1.0)
    a = a.astype(np.float32) / scale
    if a.ndim == 3:
        if a.shape[2] == 4:                         # transparent pixels count as white paper
            alpha = a[..., 3:4]
            a = a[..., :3] * alpha + (1 - alpha)
        a = a[..., :3].mean(axis=-1)
    g = np.asarray(Image.fromarray(a, mode="F").resize((C.N, C.N), Image.BOX))
    lo, hi = float(g.min()), float(g.max())
    if hi - lo < 0.1:
        return None
    b = g > 0.5 * (lo + hi)
    if b.mean() > 0.5:
        b = ~b
    return b.astype(np.uint8)


def get_mask(source, preset, family, seed, drawn, uploaded):
    """Returns (mask or None, description)."""
    if source == "Preset":
        name = preset if preset in PRESETS else next(iter(PRESETS))
        return np.asarray(PRESETS[name](), np.uint8), f"preset: {name}"
    if source == "Random clip":
        f = C.FAMILIES.index(family) if family in C.FAMILIES else 0
        s = int(seed or 0)
        return data.generate(f, s)[0], f"random clip: {C.FAMILIES[f]}, seed {s}"
    img, what = (drawn, "drawn mask") if source == "Draw" else (uploaded, "uploaded mask")
    return image_to_mask(img), what


def input_notes(mask, dose, focus):
    """Warnings for inputs outside the range in which the surrogate was trained and evaluated."""
    notes = []
    if abs(focus) > C.FOCUS_MAX + 1e-6:
        notes.append(f"|focus| = {abs(focus):.0f} nm is beyond the trained range (<= {C.FOCUS_MAX:.0f} nm): the "
                     "surrogate **extrapolates** and is not reliable here (RQ2: P95 error grows to tens of nm).")
    if not C.DOSE_MIN - 1e-6 <= dose <= C.DOSE_MAX + 1e-6:
        notes.append(f"dose {dose:.2f} is outside the evaluated range {C.DOSE_MIN:.2f}-{C.DOSE_MAX:.2f}.")
    F = data.layout_features(mask)
    if F[0] < MIN_FEATURE_NM or F[1] < MIN_FEATURE_NM:
        notes.append(f"minimum width {F[0]:.0f} nm / space {F[1]:.0f} nm is below the {MIN_FEATURE_NM:.0f} nm of the "
                     "training layouts: out-of-distribution pattern.")
    m = C.MARGIN_PX
    if mask[:m].any() or mask[-m:].any() or mask[:, :m].any() or mask[:, -m:].any():
        notes.append(f"features reach into the {m * C.DX:.0f} nm clip margin that the training layouts keep empty; "
                     "the clip is imaged as one period of a tiled layout.")
    return notes


# ==============================================================================================
# Analysis
# ==============================================================================================
def best_time(fn, repeats=3):
    """Best wall-clock seconds of fn() and its last result."""
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def defect_names(flags):
    names = [n for n, f in zip(data.DEFECTS, flags) if f]
    return ", ".join(names) if names else "none"


def pw_verdict(flags):
    """flags: (n_focus, n_dose, 4) bool from data.pw_defects -> one-line verdict."""
    bad = [(z, d, defect_names(flags[i, j])) for i, z in enumerate(C.PW_FOCUS) for j, d in enumerate(C.PW_DOSES)
           if flags[i, j].any()]
    if not bad:
        return False, "clean at all 9 corners"
    worst = "; ".join(f"{n} at dose {d:.2f} / focus {z:.0f} nm" for z, d, n in bad[:3])
    return True, f"**hotspot**: {len(bad)} of 9 corners fail ({worst}{' ...' if len(bad) > 3 else ''})"


def analyse(mask, dose, focus, run_name, apply_opc):
    """All numbers and images shown by the demo, as a dict."""
    S, th = simulator(), sim.anchored_threshold()
    model, cfg = load(run_name)
    x = torch.as_tensor(mask, dtype=torch.float32)
    bl = sim.band_limited_mask(mask[None].astype(np.float32), 32)
    out = dict(mask=mask, th=th, dose=dose, focus=focus)
    with torch.no_grad():
        S.aerial(x, focus)                                   # warm-up: builds and caches the pupils
        t_sim, aer_sim = best_time(lambda: S.aerial(x, focus)[0].numpy())
        t_nn, aer_nn = best_time(lambda: models.predict(model, cfg, bl, focus)[0])
        pw_sim = np.stack([S.aerial(x, z)[0].numpy() for z in C.PW_FOCUS])
    pw_nn = np.stack([models.predict(model, cfg, bl, z)[0] for z in C.PW_FOCUS])
    out.update(t_sim=t_sim, t_nn=t_nn, aer_sim=aer_sim, aer_nn=aer_nn, rmse=evaluate.rmse(aer_nn, aer_sim))

    # printed pattern and contour agreement at the selected condition
    lat_sim, lat_nn = sim.resist_latent(aer_sim, 256), sim.resist_latent(aer_nn, 256)
    p_sim, p_nn = (dose * sim.resist_latent(a, C.N) > th for a in (aer_sim, aer_nn))
    sites = data.edge_samples(mask)
    ok = sites["kind"] != 2                                  # corner sites excluded, as in the evaluation
    e_sim, e_nn = data.epe(lat_sim, sites, dose, th)[ok], data.epe(lat_nn, sites, dose, th)[ok]
    out.update(lat_sim=lat_sim, lat_nn=lat_nn, iou=evaluate.iou(p_nn, p_sim), n_sites=int(ok.sum()),
               depe=evaluate.abs_stats(e_nn - e_sim), epe_sim=evaluate.abs_stats(e_sim),
               defects_sim=defect_names(data.defects(mask, p_sim)), defects_nn=defect_names(data.defects(mask, p_nn)))

    # process-window hotspot verdicts: simulator (ground truth), surrogate + the same rule, CNN classifier
    out["pw_sim"] = pw_verdict(data.pw_defects(mask, pw_sim, th))
    out["pw_nn"] = pw_verdict(data.pw_defects(mask, pw_nn, th))
    cnn = load("hotspot_cnn_S1")
    if cnn is not None:
        gray = mask.astype(np.float32).reshape(64, 2, 64, 2).mean(axis=(1, 3))
        out["cnn_prob"] = float(models.predict_hotspot(cnn[0], gray[None])[0])

    # learned OPC: one forward pass, then sign-off of the corrected mask with the simulator
    net = load("opcnet") if apply_opc else None
    if net is not None:
        t_opc, m_opc = best_time(lambda: opc.learned_opc(net[0], mask[None].astype(np.float32))[0], repeats=1)
        with torch.no_grad():
            aer_opc = S.aerial(torch.as_tensor(m_opc, dtype=torch.float32), focus)[0].numpy()
        lat_opc = sim.resist_latent(aer_opc, 256)
        before, after = (opc.signoff(mask[None], m[None], S)[0] for m in (mask, m_opc))
        out["opc"] = dict(mask=m_opc, seconds=t_opc, lat=lat_opc, before=before, after=after,
                          epe_here=evaluate.abs_stats(data.epe(lat_opc, sites, dose, th)[ok]))
    return out


# ==============================================================================================
# Figure and text
# ==============================================================================================
def make_figure(r, label):
    viz.style()
    has_opc = "opc" in r
    n = 5 if has_opc else 4
    fig = Figure(figsize=(3.3 * n, 3.8), facecolor="white", layout="constrained")
    axs = fig.subplots(1, n)
    mask, th, dose = r["mask"], r["th"], r["dose"]
    cond = f"dose {dose:.2f}, focus {r['focus']:.0f} nm"
    below = dict(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)   # legends under the panels
    viz.show_mask(axs[0], mask, "(a) Target layout (mask)")
    viz.show_image(axs[1], sim.fourier_resample(r["aer_sim"], 256), "(b) Aerial image, simulator", colorbar=fig,
                   label="Relative intensity")
    err = sim.fourier_resample(r["aer_nn"] - r["aer_sim"], 256)
    lim = max(float(np.abs(err).max()), 0.02)
    viz.show_image(axs[2], err, "(c) Surrogate - simulator", cmap="RdBu_r", vmin=-lim, vmax=lim, colorbar=fig,
                   label="Intensity error")
    viz.overlay(axs[3], mask, [(r["lat_sim"], dose, th, viz.INK, "-"), (r["lat_nn"], dose, th, viz.BLUE, "--")],
                f"(d) Printed, {cond}")
    axs[3].legend(handles=[Line2D([], [], color=viz.INK, ls="-", label="simulator"),
                           Line2D([], [], color=viz.BLUE, ls="--", label=label.split(" (")[0])],
                  fontsize=7, ncol=2, **below)
    if has_opc:
        o = r["opc"]
        viz.show_mask(axs[4], o["mask"], "(e) Learned-OPC mask + simulated print")
        viz.contour(axs[4], np.kron(mask, np.ones((2, 2))).astype(float), 0.5, viz.INK, lw=0.8, ls=":")
        viz.contour(axs[4], o["lat"], th / dose, viz.ORANGE)
        axs[4].legend(handles=[Line2D([], [], color=viz.INK, ls=":", lw=0.8, label="target"),
                               Line2D([], [], color=viz.ORANGE, label="printed (simulator)")],
                      fontsize=7, ncol=2, **below)
    for a in axs:
        a.set_xlabel("x (nm)")
    axs[0].set_ylabel("y (nm)")
    return fig


def make_summary(r, label, origin, notes):
    d, hot_sim, hot_nn = r["depe"], r["pw_sim"], r["pw_nn"]
    agree = "agrees with" if hot_sim[0] == hot_nn[0] else "**disagrees with**"
    lines = [
        f"**Input** - {origin}; dose {r['dose']:.2f}, focus {r['focus']:.0f} nm; surrogate: {label}.",
        "",
        "| | Simulator (Abbe, 149 source points) | Surrogate |",
        "|---|---|---|",
        f"| Aerial image, one clip (ms) | {1e3 * r['t_sim']:.1f} | {1e3 * r['t_nn']:.1f} |",
        f"| Defects at this condition | {r['defects_sim']} | {r['defects_nn']} |",
        f"| Process window, 3 doses x 3 focus | {hot_sim[1]} | {hot_nn[1]} |",
        "",
        f"**Contour agreement** (surrogate vs simulator, {r['n_sites']} edge sites, corners excluded): "
        f"mean {d['mean']:.2f} nm, P95 {d['p95']:.2f} nm, max {d['max']:.1f} nm; printed IoU {r['iou']:.3f}; "
        f"aerial RMSE {r['rmse']:.4f}. The surrogate's process-window verdict {agree} the simulator's.",
    ]
    if "cnn_prob" in r:
        t = cnn_threshold()
        lines += ["", f"**CNN hotspot classifier** (mask only, no imaging): probability {r['cnn_prob']:.2f} -> "
                      f"{'**hotspot**' if r['cnn_prob'] >= t else 'clean'} at its operating threshold {t:.2f}."]
    if "opc" in r:
        o = r["opc"]
        b, a = o["before"], o["after"]
        yn = lambda v: "yes" if v else "no"  # noqa: E731
        lines += ["", f"**Learned OPC** (one forward pass, {1e3 * o['seconds']:.1f} ms), signed off by the simulator: "
                      f"mean EPE to target at this condition {r['epe_sim']['mean']:.1f} -> "
                      f"{o['epe_here']['mean']:.1f} nm, at nominal dose / focus {b['epe_mean']:.1f} -> "
                      f"{a['epe_mean']:.1f} nm; process-window defect {yn(b['pw_defect'])} -> {yn(a['pw_defect'])} "
                      "(drawn mask -> corrected mask)."]
    lines += ["", "Runtimes are single-clip CPU times on this machine; the report's speed comparison uses batches "
                  "of 256 clips, where the batched simulator and the surrogate are about equally fast."]
    if notes:
        lines += ["", "**Warnings**", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines)


def run(source, preset, family, seed, drawn, uploaded, dose, focus, surrogate, apply_opc):
    """Everything behind the 'Run' button. Returns (matplotlib Figure or None, markdown summary)."""
    if not SURROGATES:
        return None, f"No surrogate checkpoint found in `{C.CKPT_DIR}` - run `python scripts/2_train.py` first."
    label = surrogate if surrogate in SURROGATES else next(iter(SURROGATES))
    dose, focus = float(dose), abs(float(focus))             # the imaging model is symmetric in +/- focus
    mask, origin = get_mask(source, preset, family, seed, drawn, uploaded)
    if mask is None or not mask.any():
        return None, "The mask is empty - draw or upload a pattern (features in one colour on a plain background)."
    r = analyse(mask, dose, focus, SURROGATES[label], bool(apply_opc))
    return make_figure(r, label), make_summary(r, label, origin, input_notes(mask, dose, focus))


# ==============================================================================================
# Web page
# ==============================================================================================
def build_ui():
    import gradio as gr

    with gr.Blocks(title="Neural surrogate lithography") as page:
        gr.Markdown("# Neural surrogate lithography\nCompare a neural surrogate with a physics-based ArF-immersion "
                    "lithography simulator on one 1.024 um layout clip.\n\n" + RANGE_NOTE)
        with gr.Row():
            with gr.Column(scale=1):
                source = gr.Radio(list(SOURCES), value="Preset", label="Layout source")
                preset = gr.Dropdown(list(PRESETS), value=next(iter(PRESETS)), label="Preset")
                with gr.Row(visible=False) as random_row:
                    family = gr.Dropdown(list(C.FAMILIES), value=C.FAMILIES[1], label="Family")
                    seed = gr.Number(value=1, precision=0, label="Seed")
                drawn = gr.Sketchpad(label="Draw the features (any colour on the blank canvas)", type="numpy",
                                     visible=False)
                uploaded = gr.Image(label="Upload a mask image (resampled to 128 x 128 and thresholded)",
                                    type="numpy", visible=False)
                dose = gr.Slider(*DOSE_SLIDER, value=1.0, step=0.01, label="Dose (relative to nominal)")
                focus = gr.Slider(*FOCUS_SLIDER, value=0.0, step=5.0, label="|Focus| (nm)")
                surrogate = gr.Dropdown(list(SURROGATES), value=next(iter(SURROGATES), None), label="Surrogate")
                apply_opc = gr.Checkbox(value=False, label="Also correct the mask with the learned OPC network")
                button = gr.Button("Run", variant="primary")
            with gr.Column(scale=3):
                plot = gr.Plot(label="Simulator vs surrogate")
                summary = gr.Markdown()
        source.change(lambda s: (gr.update(visible=s == "Preset"), gr.update(visible=s == "Random clip"),
                                 gr.update(visible=s == "Draw"), gr.update(visible=s == "Upload")),
                      source, [preset, random_row, drawn, uploaded])
        inputs = [source, preset, family, seed, drawn, uploaded, dose, focus, surrogate, apply_opc]
        button.click(run, inputs, [plot, summary])
        page.load(run, inputs, [plot, summary])
    return page


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args()
    build_ui().launch(share=a.share, server_port=a.port, server_name=os.environ.get("GRADIO_SERVER_NAME"))
