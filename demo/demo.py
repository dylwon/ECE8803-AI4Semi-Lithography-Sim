"""Gradio demo - Neural Surrogate Lithography (Deployment).

Pick, generate or draw a 1.024 um layout clip, choose a process condition (dose, focus) and compare the
neural surrogate with the physics simulator: printed contours, edge-placement agreement (nm), runtime,
hotspot risk across the process window and an optional learned-OPC correction.

Run:  python demo/demo.py            (local, http://127.0.0.1:7860)
      python demo/demo.py --share    (temporary public link)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import gradio as gr  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from litho import config as C, data_gen as data, mask_correction as opc, models  # noqa: E402
from litho import plotting as viz, simulator as sim  # noqa: E402

torch.set_num_threads(4)
viz.style()
SIM = sim.Simulator(n_out=32)
TH = sim.anchored_threshold()
SURROGATES = {label: name for label, name in (("FNO-FiLM (headline)", "fno_film_S1"), ("U-Net-FiLM", "unet_film_S1"),
                                              ("Small CNN (baseline B2)", "cnn_S1"))
              if (C.CKPT_DIR / f"{name}.pt").exists()}
_CACHE = {}


def model(name):
    if name not in _CACHE:
        _CACHE[name] = models.load(name)[:2] if (C.CKPT_DIR / f"{name}.pt").exists() else None
    return _CACHE[name]


SCOPE = (f"**Scope (valid inputs).** ArF immersion: lambda = {C.WAVELENGTH:.0f} nm, NA = {C.NA}, conventional source "
         f"sigma = {C.SIGMA_OUT}; dark-field binary mask, Manhattan features >= 40 nm on an 8 nm grid; clip "
         f"{C.N * C.DX / 1000:.3f} um (periodic tile, 96 nm edge margin); dose {C.DOSE_MIN:.2f}-{C.DOSE_MAX:.2f} x nominal; "
         f"|focus| <= {C.FOCUS_MAX:.0f} nm. Process window for hotspots: dose {C.PW_DOSES[0]}-{C.PW_DOSES[-1]}, "
         f"|focus| <= {C.PW_FOCUS[-1]:.0f} nm. Not modelled: 3D-mask/polarization effects, resist chemistry, stochastics.")


def presets():
    p = {"Demo clip (Figure 1)": data.demo_layout()}
    for f, seed in ((0, 11), (1, 7), (2, 5), (3, 3), (4, 2)):
        p[f"{C.FAMILIES[f]} example"] = data.generate(f, 880300 + seed)[0]
    return p


PRESETS = presets()


def mask_from_image(img):
    """Sketch / upload -> 128 x 128 binary mask: dark or painted pixels become clear features."""
    if isinstance(img, dict):
        img = img.get("composite")
    if img is None:
        return None
    a = np.asarray(img).astype(np.float32)
    if a.ndim == 2:
        ink = a < 128
    elif a.shape[-1] == 4:
        ink = (a[..., 3] > 128) & (a[..., :3].mean(-1) < 128)
    else:
        ink = a[..., :3].mean(-1) < 128
    small = np.asarray(Image.fromarray((ink * 255).astype(np.uint8)).resize((C.N, C.N), Image.BOX)) > 127
    m = small.astype(np.uint8)
    m[:C.MARGIN_PX] = 0; m[-C.MARGIN_PX:] = 0; m[:, :C.MARGIN_PX] = 0; m[:, -C.MARGIN_PX:] = 0
    return m


def get_mask(source, preset, family, seed, sketch, upload):
    if source == "Preset":
        return PRESETS[preset], preset
    if source == "Random clip":
        f = C.FAMILIES.index(family)
        seed = 0 if seed is None else int(seed)          # a cleared Number box arrives as None
        return data.generate(f, seed)[0], f"{family}, seed {seed}"
    m = mask_from_image(upload if upload is not None else sketch)
    if m is None or m.sum() == 0:
        raise gr.Error("Draw (or upload) at least one feature inside the design window.")
    return m, "user layout"


def pw_defects(mask, aerial_by_focus):
    lat = sim.resist_latent(np.asarray(aerial_by_focus, np.float32), C.N)
    found = []
    for z, l in zip(C.PW_FOCUS, lat):
        for d in C.PW_DOSES:
            f = data.defects(mask, d * l > TH)
            if f.any():
                found.append(f"{'/'.join(n for n, v in zip(data.DEFECTS, f) if v)} @ dose {d:.2f}, focus {z:.0f} nm")
    return found


def run(source, preset, family, seed, sketch, upload, dose, focus, surrogate_label, do_opc):
    if not SURROGATES:
        raise gr.Error("No trained surrogate found in results/2_train/checkpoints - run scripts/2_train.py first.")
    mask, desc = get_mask(source, preset, family, seed, sketch, upload)
    z = abs(float(focus))
    warn = []
    if not C.DOSE_MIN <= dose <= C.DOSE_MAX:
        warn.append(f"dose {dose:.2f} is outside the trained range {C.DOSE_MIN}-{C.DOSE_MAX} (resist step is analytic, but treat as extrapolation)")
    if z > C.FOCUS_MAX:
        warn.append(f"|focus| {z:.0f} nm exceeds the training range ({C.FOCUS_MAX:.0f} nm): surrogate is extrapolating")
    mt = torch.as_tensor(mask, dtype=torch.float32)
    bl = sim.band_limited_mask(mask.astype(np.float32), 32)[None]
    net, cfg = model(SURROGATES[surrogate_label])

    with torch.no_grad():
        SIM.aerial(mt, z); models.predict(net, cfg, bl, z)                   # warm-up
        t0 = time.perf_counter(); a_sim = SIM.aerial(mt, z)[0].numpy(); t_sim = time.perf_counter() - t0
        t0 = time.perf_counter(); a_nn = models.predict(net, cfg, bl, z)[0]; t_nn = time.perf_counter() - t0
    l_sim, l_nn = sim.resist_latent(a_sim, 256), sim.resist_latent(a_nn, 256)
    sites = data.edge_samples(mask)
    ok = sites["kind"] != 2
    e_sim, e_nn = data.epe(l_sim, sites, dose, TH), data.epe(l_nn, sites, dose, TH)
    d = np.abs(e_nn - e_sim)[ok]

    with torch.no_grad():
        sim_pw = np.stack([SIM.aerial(mt, f)[0].numpy() for f in C.PW_FOCUS])
        nn_pw = np.stack([models.predict(net, cfg, bl, f)[0] for f in C.PW_FOCUS])
    hs_sim, hs_nn = pw_defects(mask, sim_pw), pw_defects(mask, nn_pw)
    hcnn = model("hotspot_cnn_S1")
    p_cnn = float(models.predict_hotspot(hcnn[0], mask.reshape(64, 2, 64, 2).mean((1, 3))[None])[0]) if hcnn else None
    hs_json = C.EVAL_DIR / "hotspots.json"
    t_cnn = json.loads(hs_json.read_text())["S1"]["cnn"]["threshold"] if hs_json.exists() else 0.5

    ncol = 4 if do_opc and model("opcnet") else 3
    fig, axs = plt.subplots(1, ncol, figsize=(3.4 * ncol, 3.6))
    viz.overlay(axs[0], mask, [(l_sim, dose, TH, viz.INK, "-"), (l_nn, dose, TH, viz.BLUE, "--")],
                f"Printed @ dose {dose:.2f}, focus {focus:.0f} nm")
    axs[0].plot([], [], color=viz.INK, label="simulator"); axs[0].plot([], [], color=viz.BLUE, ls="--", label="surrogate")
    axs[0].legend(fontsize=7, loc="lower right")
    viz.show_image(axs[1], sim.fourier_resample(a_sim, 256), "Aerial image (simulator)", colorbar=fig, label="rel. intensity")
    err = sim.fourier_resample(a_nn - a_sim, 256)
    viz.show_image(axs[2], err, "Surrogate - simulator", cmap="RdBu_r", vmin=-0.05, vmax=0.05, colorbar=fig)
    viz.contour(axs[2], l_sim, TH / dose, viz.INK, lw=0.7)
    opc_txt = ""
    if ncol == 4:
        onet = model("opcnet")[0]
        m_opc = opc.learned_opc(onet, mask[None].astype(np.float32))[0]
        with torch.no_grad():
            l_opc = sim.resist_latent(SIM.aerial(torch.as_tensor(m_opc, dtype=torch.float32), z)[0].numpy(), 256)
        axs[3].imshow(m_opc, cmap=viz.MASK_CMAP, extent=viz.EXTENT, vmin=0, vmax=1, interpolation="nearest")
        viz.contour(axs[3], np.kron(mask, np.ones((2, 2))).astype(float), 0.5, viz.INK, lw=0.8, ls=":")
        viz.contour(axs[3], l_opc, TH / dose, viz.GREEN)
        viz.frame(axs[3], "Learned-OPC mask + printed (sim)")
        e_opc = data.epe(l_opc, sites, dose, TH)
        if ok.any():
            opc_txt = (f"\n**Learned OPC** (one forward pass, verified with the simulator): mean |EPE| to target "
                       f"{np.abs(e_sim[ok]).mean():.2f} nm (drawn mask) -> {np.abs(e_opc[ok]).mean():.2f} nm "
                       f"(corrected mask).")
    fig.tight_layout()

    rec = json.loads((C.EVAL_DIR / "speed.json").read_text()) if (C.EVAL_DIR / "speed.json").exists() else {}
    batch_txt = ""
    if rec and SURROGATES[surrogate_label] in rec:
        batch_txt = (f" Batched benchmark (256 clips, CPU): simulator {rec['torch_abbe_batched']:.2f} ms/clip, "
                     f"NumPy reference {rec['numpy_reference_cached_pupils']:.1f} ms/clip, surrogate "
                     f"{rec[SURROGATES[surrogate_label]]:.2f} ms/clip.")
    if ok.any():
        agree_txt = (f"**Contour agreement** (surrogate vs simulator, {ok.sum()} edge sites): mean |dEPE| "
                     f"**{d.mean():.2f} nm**, P95 {np.percentile(d, 95):.2f} nm, max {d.max():.2f} nm.")
        fidelity_txt = f"**Litho fidelity** (simulator vs drawn target): mean |EPE| {np.abs(e_sim[ok]).mean():.2f} nm."
    else:   # every edge site is within 16 nm of a corner (features of only a few pixels): no EPE statistics
        agree_txt = ("**Contour agreement:** no side or line-end edge sites; the features are too small for EPE "
                     "(draw features >= 40 nm wide).")
        fidelity_txt = "**Litho fidelity:** --"
    md = [f"### {desc}: dose {dose:.2f} x nominal, focus {focus:.0f} nm", agree_txt, fidelity_txt,
          f"**Runtime, this single clip:** simulator {1e3 * t_sim:.1f} ms vs surrogate {1e3 * t_nn:.1f} ms.{batch_txt}",
          "**Process-window hotspot check** (dose 0.95-1.05 x focus 0/30/60 nm):",
          f"- simulator (ground truth): {'HOTSPOT - ' + '; '.join(hs_sim[:3]) if hs_sim else 'clean'}",
          f"- surrogate + rule: {'HOTSPOT - ' + '; '.join(hs_nn[:3]) if hs_nn else 'clean'}"]
    if p_cnn is not None:
        md.append(f"- CNN classifier: hotspot probability {p_cnn:.2f} -> {'HOTSPOT' if p_cnn >= t_cnn else 'clean'} "
                  f"(flag threshold {t_cnn:.2f}, set for 95 % recall on validation clips)")
    if warn:
        md.append("**Warning:** " + "; ".join(warn))
    md.append(opc_txt)
    return fig, "\n\n".join(md)


def build():
    with gr.Blocks(title="Neural Surrogate Lithography") as demo:
        gr.Markdown("# Neural Surrogate Lithography\nPhysics simulator vs neural surrogate for ArF immersion "
                    "lithography. Choose a layout and a process condition, then press **Run**.")
        gr.Markdown(SCOPE)
        with gr.Row():
            with gr.Column(scale=1):
                source = gr.Radio(["Preset", "Random clip", "Draw / upload"], value="Preset", label="Layout source")
                preset = gr.Dropdown(list(PRESETS), value=list(PRESETS)[0], label="Preset")
                with gr.Row():
                    family = gr.Dropdown(list(C.FAMILIES), value=C.FAMILIES[1], label="Family")
                    seed = gr.Number(value=1, precision=0, label="Seed")
                sketch = gr.Sketchpad(label="Draw features in black (512 px canvas = 1.024 um)", type="numpy",
                                      image_mode="RGBA", canvas_size=(512, 512),
                                      brush=gr.Brush(default_size=24, colors=["#000000"], color_mode="fixed"))
                upload = gr.Image(label="...or upload a mask image (dark = feature)", type="numpy", sources=["upload"])
                dose = gr.Slider(0.85, 1.15, value=1.0, step=0.01, label="Dose (x nominal)")
                focus = gr.Slider(-120, 120, value=0, step=5, label="Focus (nm)")
                surrogate = gr.Dropdown(list(SURROGATES), value=next(iter(SURROGATES), None), label="Surrogate model")
                do_opc = gr.Checkbox(value=False, label="Also show learned-OPC correction")
                go = gr.Button("Run", variant="primary")
            with gr.Column(scale=2):
                plot = gr.Plot(label="Printed contours and aerial-image error")
                summary = gr.Markdown()
        go.click(run, [source, preset, family, seed, sketch, upload, dose, focus, surrogate, do_opc], [plot, summary])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    # localhost by default; hosting platforms such as Hugging Face Spaces set GRADIO_SERVER_NAME=0.0.0.0
    build().launch(share=a.share, server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                   server_port=a.port, max_file_size="5mb", theme=gr.themes.Soft())
