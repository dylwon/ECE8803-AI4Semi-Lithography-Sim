"""Stage 1 - prepare the input data (CRISP-DM data understanding + data preparation).

  1. validate the physics simulator before any machine learning: (1) clear-field normalization, (2) resolution
     limit, (3) defocus symmetry, (4) source-sampling convergence, (5) threshold anchoring / Bossung / isofocal
     behaviour, (6) exactness of the band-limited 32 x 32 representation and of the SOCS decomposition
  2. generate the layout clips, simulate every clip at every focus level and label process-window hotspots
  3. dataset summary with split-leakage checks, and the layout-feature cache used by the hotspot baselines

Usage:  python scripts/1_prepare_data.py [--skip-validation] [--force] [--per-family 2000]
Output: results/1_prepare_data/ (simulator_validation.json, dataset_summary.json, fig_pipeline / fig_bossung /
        fig_validation.png), data/ (dataset.npz, dataset_<focus>nm.npz, features.npy)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from litho import config as C, data_gen as data, evaluation as evaluate, plotting as viz, simulator as sim  # noqa: E402

OUT = C.PREPARE_DIR


def validate_simulator():
    torch.set_num_threads(4)
    viz.style()
    S = sim.Simulator(n_out=32)
    TH = sim.anchored_threshold()
    out = {}

    # (1) normalization -------------------------------------------------------------------------------
    out["normalization_max_dev"] = float((S.aerial(torch.ones(C.N, C.N)) - 1).abs().max())

    # (2) resolution limit: 1:1 gratings on a clip that tiles each pitch exactly (4 nm pixels) -------------
    pitches = np.arange(64, 257, 8)
    contrast = []
    for p in pitches:
        k = max(1, int(round(1024 / p)))
        n = k * p // 4
        I = sim.aerial_image_np(sim.grating_mask(p / 2, p, n=n, dx=4.0), dx=4.0)
        contrast.append(float((I.max() - I.min()) / (I.max() + I.min())))
    cutoff = C.WAVELENGTH / (C.NA * (1 + C.SIGMA_OUT))
    out["resolution"] = dict(theory_min_pitch_nm=cutoff, pitches_nm=pitches.tolist(), contrast=contrast,
                             first_resolved_pitch_nm=int(pitches[np.argmax(np.array(contrast) > 1e-3)]))

    # (3) defocus symmetry --------------------------------------------------------------------------------
    demo = data.demo_layout()
    dm = torch.tensor(demo, dtype=torch.float32)
    out["defocus_symmetry_max_dev"] = float((S.aerial(dm, 60.0) - S.aerial(dm, -60.0)).abs().max())

    # (4) source-sampling convergence -------------------------------------------------------------------
    ref = sim.Simulator(n_src=61, n_out=32)
    ref_img = ref.aerial(dm, 45.0)
    ref_cd = sim.grating_cd(C.ANCHOR_LINE, C.ANCHOR_PITCH, 45.0, 1.0, TH, sim=ref)
    conv = []
    for n in (5, 7, 9, 11, 13, 15, 17, 21, 25):
        s_n = sim.Simulator(n_src=n, n_out=32)
        conv.append(dict(n_grid=n, points=s_n.n_source,
                         max_rel_err=float((s_n.aerial(dm, 45.0) - ref_img).abs().max() / ref_img.max()),
                         cd_err_nm=float(sim.grating_cd(C.ANCHOR_LINE, C.ANCHOR_PITCH, 45.0, 1.0, TH, sim=s_n) - ref_cd)))
    out["source_convergence"] = dict(reference_points=ref.n_source, chosen_grid=C.SOURCE_N, rows=conv)

    # (5) threshold anchoring, Bossung curves, depth of focus, isofocal 1:1 grating --------------------------
    focus = np.arange(-90, 91, 15.0)
    doses = (0.95, 1.00, 1.05)
    boss = evaluate.bossung(C.ANCHOR_LINE, C.ANCHOR_PITCH, focus, doses, TH)
    dof = {f"{d:.2f}": evaluate.depth_of_focus(focus, boss[d], C.ANCHOR_LINE) for d in doses}
    in_spec_all = np.all([np.abs(boss[d] - C.ANCHOR_LINE) <= 0.1 * C.ANCHOR_LINE for d in doses], axis=0)
    dof_el = evaluate.depth_of_focus(focus, np.where(in_spec_all, C.ANCHOR_LINE, 0.0), C.ANCHOR_LINE)
    th11 = sim.anchored_threshold(64.0, 128.0)
    iso11 = [sim.grating_cd(64.0, 128.0, z, 1.0, th11) for z in (0.0, 30.0, 60.0, 90.0)]
    out["resist"] = dict(threshold=TH, anchor_line_nm=C.ANCHOR_LINE, anchor_pitch_nm=C.ANCHOR_PITCH,
                         anchor_cd_nominal_nm=sim.grating_cd(C.ANCHOR_LINE, C.ANCHOR_PITCH, 0.0, 1.0, TH),
                         bossung={f"{d:.2f}": boss[d].round(2).tolist() for d in doses}, focus_nm=focus.tolist(),
                         dof_nm_by_dose=dof, dof_nm_at_el10=dof_el,
                         isofocal_1to1_threshold=th11, isofocal_1to1_cd_nm=[round(v, 2) for v in iso11])

    # (6) band-limited representation + SOCS ------------------------------------------------------------------
    I128 = sim.aerial_image_np(demo.astype(np.float64), 30.0)
    I32 = S.aerial(dm, 30.0)[0].numpy()
    spec = np.abs(np.fft.fft2(I128)) ** 2
    k = np.fft.fftfreq(C.N, 1 / C.N)
    kk = np.hypot(k[:, None], k[None, :])
    band = 2 * C.NA / C.WAVELENGTH * C.N * C.DX
    clips = np.stack([data.generate(f, 4242 + i)[0] for f in range(5) for i in range(8)]).astype(np.float32)
    X = torch.tensor(clips)
    full = S.aerial(X, 30.0)
    _, w = S.socs(30.0)
    socs = []
    for kk_ in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, len(w)):
        socs.append(dict(k=int(kk_), energy=float(w[:kk_].sum() / w.sum()),
                         max_abs_err=float((S.aerial_socs(X, 30.0, kk_) - full).abs().max())))
    out["band_limit"] = dict(
        cutoff_cycles_per_clip=band,
        max_abs_err_32grid_vs_numpy128=float(np.abs(sim.fourier_resample(I32, C.N) - I128).max()),
        spectral_energy_beyond_cutoff=float(spec[kk > band + 1e-6].sum() / spec[kk > 0].sum()),
        socs=socs, tcc_rank=int(len(w)))

    # Figure 1 - pipeline on the demo layout ---------------------------------------------------------------
    corners = [(1.0, 0.0), (0.95, 60.0), (1.05, 60.0)]
    lat = {z: sim.resist_latent(S.aerial(dm, z)[0].numpy(), 256) for z in (0.0, 60.0)}
    fl = {f"dose {d:.2f}, focus {z:.0f} nm": data.defects(demo, d * sim.resist_latent(S.aerial(dm, z)[0].numpy(), C.N) > TH)
          for d, z in corners}
    out["demo_defects"] = {k_: [n for n, v in zip(data.DEFECTS, v) if v] for k_, v in fl.items()}
    fig, axs = plt.subplots(1, 4, figsize=(10.5, 2.9))
    viz.show_mask(axs[0], demo, "(a) Target layout (mask)")
    viz.show_image(axs[1], sim.fourier_resample(S.aerial(dm, 0.0)[0].numpy(), 256), "(b) Aerial image, nominal",
                   colorbar=fig, label="Relative intensity")
    viz.overlay(axs[2], demo, [(lat[0.0], 1.0, TH, viz.BLUE, "-")], "(c) Printed, dose 1.00 / focus 0")
    viz.overlay(axs[3], demo, [(lat[60.0], 0.95, TH, viz.ORANGE, "-")], "(d) Printed, dose 0.95 / focus 60 nm")
    axs[3].annotate("isolated line < 20% printed\n(missing-feature hotspot)", xy=(216, 224), xytext=(300, 330),
                    fontsize=7, color=viz.RED, arrowprops=dict(arrowstyle="->", color=viz.RED, lw=0.8))
    for a in axs:
        a.set_xlabel("x (nm)")
    axs[0].set_ylabel("y (nm)")
    fig.tight_layout()
    viz.savefig(fig, OUT / "fig_pipeline.png")

    # Figure 2 - Bossung curves and resolution limit ---------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.2))
    a1.axhspan(0.9 * C.ANCHOR_LINE, 1.1 * C.ANCHOR_LINE, color=viz.GRID, alpha=0.7, lw=0)
    for (d, cd), col, mk in zip(boss.items(), viz.SERIES, "os^"):
        a1.plot(focus, cd, color=col, marker=mk, ms=4, lw=1.8, mec="white", mew=0.5, label=f"dose {d:.2f}")
    a1.set_xlabel("Focus (nm)"); a1.set_ylabel("Printed CD (nm)")
    a1.set_title(f"Bossung: {C.ANCHOR_LINE:.0f} nm lines / {C.ANCHOR_PITCH:.0f} nm pitch (spec +/-10%)", loc="left",
                 fontsize=9)
    a1.legend(fontsize=7, loc="lower center", ncol=3); viz.clean_axes(a1)
    a2.plot(pitches, contrast, color=viz.BLUE, marker="o", ms=3, lw=1.6)
    a2.axvline(cutoff, color=viz.RED, ls="--", lw=1)
    a2.text(cutoff + 4, 0.30 * max(contrast), f"lambda/(NA(1+sigma)) = {cutoff:.0f} nm", color=viz.RED, fontsize=7)
    a2.set_xlabel("Pitch, 1:1 lines (nm)"); a2.set_ylabel("Aerial-image contrast")
    a2.set_title("Resolution limit", loc="left", fontsize=9); viz.clean_axes(a2)
    fig.tight_layout()
    viz.savefig(fig, OUT / "fig_bossung.png")

    # Validation figure - source convergence and SOCS truncation ---------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.0))
    a1.semilogy([r["points"] for r in conv], [r["max_rel_err"] for r in conv], "o-", color=viz.BLUE, ms=4)
    a1.axhline(0.01, color=viz.RED, ls="--", lw=1); a1.axvline(sim.Simulator().n_source, color=viz.MUTED, ls=":", lw=1)
    a1.set_xlabel("Source points"); a1.set_ylabel(f"Max rel. error vs {ref.n_source}-pt source")
    a1.set_title("Source-sampling convergence (1% criterion)", loc="left", fontsize=9); viz.clean_axes(a1)
    a2.semilogy([r["k"] for r in socs][:-1], [r["max_abs_err"] for r in socs][:-1], "o-", color=viz.ORANGE, ms=4,
                label="max |I_SOCS - I_Abbe|")
    a2.semilogy([r["k"] for r in socs][:-1], [1 - r["energy"] + 1e-9 for r in socs][:-1], "s--", color=viz.GREEN,
                ms=4, label="TCC energy not captured")
    a2.set_xlabel("SOCS kernels K"); a2.set_title("Hopkins/SOCS truncation (focus 30 nm)", loc="left", fontsize=9)
    a2.legend(fontsize=7); viz.clean_axes(a2)
    fig.tight_layout()
    viz.savefig(fig, OUT / "fig_validation.png")

    (OUT / "simulator_validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k_: v for k_, v in out.items() if k_ not in ("resolution", "source_convergence")}, indent=1)[:3000])


def summarize(ds, sp):
    """Per-family label statistics, provenance and split-leakage checks."""
    fam = {}
    for f, name in enumerate(C.FAMILIES):
        sel = ds.family == f
        fl = ds.defects[sel]
        fam[name] = dict(
            clips=int(sel.sum()), hotspot_rate=float(ds.hotspot[sel].mean()),
            nominal_only_rate=float(fl[:, C.PW_FOCUS.index(0.0), C.PW_DOSES.index(1.0)].any(-1).mean()),
            pattern_density=float(ds.masks[sel].mean()),
            defect_rates={d: float(fl[..., k].any(axis=(1, 2)).mean()) for k, d in enumerate(data.DEFECTS)},
        )
    return dict(meta=ds.meta, n_clips=len(ds), n_aerial_images=int(np.prod(ds.aerial.shape[:2])),
                hotspot_rate=float(ds.hotspot.mean()), families=fam, splits=data.leakage_report(ds, sp))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-validation", action="store_true", help="skip the simulator checks and Figures 1-2")
    ap.add_argument("--force", action="store_true", help="rebuild the dataset in data/ even if it exists (~6 min)")
    ap.add_argument("--per-family", type=int, default=2000)
    a = ap.parse_args()
    C.ensure_dirs()
    if not a.skip_validation:
        print("[1/3] validating the simulator", flush=True)
        validate_simulator()
    torch.set_num_threads(8)
    if a.force or not C.DATASET_PATH.exists():
        print("[2/3] building the dataset", flush=True)
        data.build_dataset(a.per_family)
        (C.DATA_DIR / "features.npy").unlink(missing_ok=True)
    else:
        print(f"[2/3] {C.DATASET_PATH.name} exists - skipped (use --force to rebuild)", flush=True)
    ds = data.Dataset()
    summary = summarize(ds, data.splits(ds))
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print("[3/3] layout features", flush=True)
    data.cached_features(ds)
    print(json.dumps({k: v["hotspot_rate"] for k, v in summary["families"].items()}, indent=2))
