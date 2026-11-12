"""Stage 4 - report (CRISP-DM evaluation + deployment): the result figures, the engineering-impact estimate and the
README summary - all generated from the saved results of stages 1 and 3, no hand-copied values.

Usage:  python scripts/4_report.py
Output: results/4_report/: fig_*.png, impact.json, summary_table.md
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from litho import config as C, data_gen as data, evaluation as evaluate, plotting as viz, simulator as sim  # noqa: E402

viz.style()
EVAL, OUT = C.EVAL_DIR, C.REPORT_DIR
TH = sim.anchored_threshold()


def load_json(path):
    if not path.exists():
        print(f"  (missing {path.name})")
        return {}
    return json.loads(path.read_text())


def load_npz(path):
    if not path.exists():
        print(f"  (missing {path.name})")
        return None
    return np.load(path, allow_pickle=False)


# ==============================================================================================
# Figures (each is skipped if its inputs are missing)
# ==============================================================================================
def fig_workflow():
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.3); ax.axis("off")
    rows = [
        (2.35, "Offline (CRISP-DM: data understanding -> preparation -> modeling)", [
            ("Physics simulator", "Abbe imaging, 149-pt source\nthreshold resist, validated"),
            ("Layout generator", "5 families, 10k clips\n1.024 um, 8 nm grid"),
            ("Dataset + labels", "7 focus levels, dose analytic\nPW hotspot rule, EPE sites"),
            ("Train surrogates", "U-Net / FNO (FiLM focus)\nhotspot CNN, OPCNet"),
        ]),
        (0.75, "Online (evaluation -> deployment)", [
            ("New layout + condition", "mask clip, dose 0.90-1.10\n|focus| <= 90 nm"),
            ("Neural surrogate", "band-limited 32x32 input\naerial image in ~ms"),
            ("Analytic resist", "diffusion + threshold\nany dose, 4 nm contour"),
            ("Decisions", "EPE (nm), hotspot flag,\nlearned OPC mask"),
        ]),
    ]
    for y, label, boxes in rows:
        ax.text(0.05, y + 0.72, label, fontsize=8.5, color=viz.INK2, weight="bold")
        for i, (title, body) in enumerate(boxes):
            x = 0.1 + i * 2.5
            ax.add_patch(FancyBboxPatch((x, y - 0.42), 2.05, 0.95, boxstyle="round,pad=0.02,rounding_size=0.08",
                                        fc="#eef4fc", ec=viz.BLUE, lw=1.2))
            ax.text(x + 1.025, y + 0.28, title, ha="center", va="center", fontsize=8.5, weight="bold", color="#184f95")
            ax.text(x + 1.025, y - 0.1, body, ha="center", va="center", fontsize=7, color=viz.INK2)
            if i < 3:
                ax.add_patch(FancyArrowPatch((x + 2.07, y + 0.05), (x + 2.48, y + 0.05), arrowstyle="-|>",
                                             mutation_scale=10, color=viz.BLUE, lw=1.2))
    ax.add_patch(FancyArrowPatch((8.85, 1.9), (3.9, 1.3), arrowstyle="-|>", mutation_scale=10, color=viz.ORANGE,
                                 lw=1.2, connectionstyle="arc3,rad=-0.15"))
    ax.text(6.6, 1.55, "trained weights", color=viz.ORANGE, fontsize=7.5)
    viz.savefig(fig, OUT / "fig_workflow.png")


def fig_dataset(ds):
    summ = load_json(C.PREPARE_DIR / "dataset_summary.json")
    fig = plt.figure(figsize=(11.5, 4.6))
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 1, 0.55, 2.0], hspace=0.35, wspace=0.12)
    rng = np.random.default_rng(3)
    for f in range(5):
        for r, hot in enumerate((False, True)):
            ax = fig.add_subplot(gs[r, f])
            i = rng.choice(np.flatnonzero((ds.family == f) & (ds.hotspot == hot)))
            lat = sim.resist_latent(ds.aerial[i, 0], 256)
            viz.overlay(ax, ds.masks[i], [(lat, 1.0, TH, viz.BLUE, "-")])
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(C.FAMILIES[f], fontsize=8.5, loc="left")
            if f == 0:
                ax.set_ylabel("hotspot" if hot else "clean", fontsize=8.5)
    ax = fig.add_subplot(gs[:, 6])
    if summ:
        fams = list(summ["families"])
        rates = np.array([[summ["families"][f]["defect_rates"][d] for d in ("bridge", "break", "missing")] for f in fams])
        tot = [summ["families"][f]["hotspot_rate"] for f in fams]
        nom = [summ["families"][f]["nominal_only_rate"] for f in fams]
        y = np.arange(len(fams))
        ax.barh(y - 0.2, tot, 0.38, color=viz.ORANGE, label="hotspot (any PW corner)")
        ax.barh(y + 0.2, nom, 0.38, color=viz.BLUE, label="fails at nominal dose/focus")
        for k, (b, br, mi) in enumerate(rates):
            ax.text(tot[k] + 0.01, k - 0.2, f"B {b:.2f} / O {br:.2f} / M {mi:.2f}", va="center", fontsize=6.5,
                    color=viz.INK2)
        ax.set_yticks(y, [f.split(" ", 1)[1] for f in fams], fontsize=8)
        ax.set_xlim(0, 0.75); ax.set_ylim(len(fams) + 1.2, -0.6); ax.set_xlabel("Fraction of clips")
        ax.legend(fontsize=7, loc="lower right"); viz.clean_axes(ax)
        ax.set_title("Labels (B bridge, O open, M missing)", fontsize=8.5, loc="left")
    viz.savefig(fig, OUT / "fig_dataset.png")


def fig_accuracy(sur):
    order = [("gauss_S1", "B1 Gaussian"), ("cnn_S1", "B2 CNN"), ("socs8", "SOCS K=8"), ("fno_film_S1", "FNO-FiLM"),
             ("unet_film_S1", "U-Net-FiLM"), ("socs24", "SOCS K=24")]
    order = [(k, n) for k, n in order if k in sur]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw=dict(width_ratios=[1, 1.3]))
    x = np.arange(len(order))
    mean = [sur[k]["S1_test"]["overall"]["depe_mean"] for k, _ in order]
    p95 = [sur[k]["S1_test"]["overall"]["depe_p95"] for k, _ in order]
    a1.bar(x - 0.2, mean, 0.4, color=viz.BLUE, label="mean |dEPE|")
    a1.bar(x + 0.2, p95, 0.4, color=viz.ORANGE, label="P95 |dEPE|")
    a1.set_yscale("log"); a1.set_xticks(x, [n for _, n in order], rotation=25, ha="right", fontsize=7.5)
    a1.set_ylabel("Contour error vs simulator (nm)"); a1.legend(fontsize=7); viz.clean_axes(a1)
    a1.set_title("(a) Held-out clips (S1 test), all focus levels", loc="left", fontsize=9)
    for (k, n), col in zip(order, viz.SERIES):
        bf = sur[k]["S1_test"]["by_focus"]
        z = [float(v) for v in bf]
        a2.plot(z, [bf[v]["depe_p95"] for v in bf], marker="o", ms=3.5, color=col, label=n)
    for k, ls, label in (("fno_film_S3", "k--", "FNO trained |z|<=45 (S3)"), ("unet_film_S3", "k:", "U-Net trained |z|<=45 (S3)")):
        if k in sur:
            bf = sur[k]["S1_test"]["by_focus"]
            a2.plot([float(v) for v in bf], [bf[v]["depe_p95"] for v in bf], ls, marker="x", ms=4, label=label)
    a2.axvspan(C.S3_TRAIN_FOCUS_MAX + 5, 95, color=viz.GRID, alpha=0.5, lw=0)
    a2.set_yscale("log"); a2.set_xlabel("|Focus| (nm)"); a2.set_ylabel("P95 |dEPE| (nm)")
    a2.legend(fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False); viz.clean_axes(a2)
    a2.set_title("(b) Error across the focus range (shaded: S3 extrapolation)", loc="left", fontsize=9)
    fig.tight_layout()
    viz.savefig(fig, OUT / "fig_accuracy.png")


def fig_examples(ds, ex):
    clips = ex["example_clip"]
    names = [("example_sim", "simulator", viz.INK, "-"), ("example_fno_film_S1", "FNO-FiLM", viz.BLUE, "--"),
             ("example_gauss_S1", "B1 Gaussian", viz.ORANGE, ":")]
    zi = [0, ds.focus_levels.index(60.0)]
    fig, axs = plt.subplots(2, 5, figsize=(10.5, 4.6))
    for r, fi in enumerate(zi):
        for c, clip in enumerate(clips):
            lats = [(sim.resist_latent(ex[k][c, fi], 256), 1.0, TH, col, ls) for k, _, col, ls in names if k in ex]
            viz.overlay(axs[r, c], ds.masks[clip], lats)
            axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
            if r == 0:
                axs[r, c].set_title(C.FAMILIES[ds.family[clip]], fontsize=8.5, loc="left")
        axs[r, 0].set_ylabel(f"focus {ds.focus_levels[fi]:.0f} nm", fontsize=8.5)
    handles = [plt.Line2D([], [], color=col, ls=ls, label=n) for k, n, col, ls in names if k in ex]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.93, bottom=0.08, wspace=0.06, hspace=0.12)
    viz.savefig(fig, OUT / "fig_examples.png")


def fig_ood(sur):
    rows = [("fno_film_S1", "FNO, S1 (all families)"), ("fno_film_S2c", "FNO, size-matched S2c"),
            ("fno_film_S2", "FNO, S2 (F1,F2,F4 only)"), ("unet_film_S1", "U-Net, S1"),
            ("unet_film_S2c", "U-Net, S2c"), ("unet_film_S2", "U-Net, S2")]
    rows = [(k, n) for k, n in rows if k in sur]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    fams = ["F3 contacts", "F5 random"]
    w = 0.8 / len(rows)
    for j, ((k, n), col) in enumerate(zip(rows, viz.SERIES)):
        vals = [sur[k]["S1_test"]["by_family"][f]["depe_p95"] for f in fams]
        ax.bar(np.arange(2) + (j - (len(rows) - 1) / 2) * w, vals, w, color=col, label=n)
    ax.set_xticks(range(2), ["F3 contacts (unseen in S2)", "F5 random (unseen in S2)"])
    ax.set_ylabel("P95 |dEPE| (nm)"); ax.legend(fontsize=7); viz.clean_axes(ax)
    ax.set_title("Out-of-distribution families", loc="left", fontsize=9)
    viz.savefig(fig, OUT / "fig_ood.png")


def fig_ablation(sur):
    """Control experiments: each panel removes one added component (U-Net and FNO side by side)."""
    groups = [
        ("Process conditioning", [("none", "{a}_nocond_S1"), ("input channel", "unet_channel_S1"), ("FiLM", "{a}_film_S1")]),
        ("Physics projection", [("no band limit", "{a}_nobl_S1"), ("band limit", "{a}_film_S1")]),
        ("Decomposition", [("end-to-end\nresist", "{a}_resist_S1"), ("aerial +\nanalytic resist", "{a}_film_S1")]),
        ("Loss (U-Net)", [("MSE", "unet_film_S1"), ("contour-\nweighted", "unet_contour_S1")]),
    ]
    fig, axs = plt.subplots(1, 5, figsize=(11.5, 3.0), gridspec_kw=dict(width_ratios=[3, 2, 2, 2, 2.6]))

    def seed_std(arch, metric="depe_p95"):
        return sur.get(f"{arch}_film_S1_seed_stats", {}).get(metric, {}).get("std", np.nan)

    for ax, (title, items) in zip(axs, groups):
        for j, (arch, col) in enumerate((("unet", viz.MUTED), ("fno", viz.BLUE))):
            vals = []
            for _, key in items:
                k = key.format(a=arch)
                ok = k in sur and (arch in k)
                vals.append(sur[k]["S1_test"]["overall"]["depe_p95"] if ok else np.nan)
            x = np.arange(len(items)) + (j - 0.5) * 0.38
            ax.bar(x, vals, 0.38, color=col, label=arch.upper() if arch == "fno" else "U-Net")
            full = [i for i, (_, key) in enumerate(items) if key.format(a=arch) == f"{arch}_film_S1" and np.isfinite(vals[i])]
            if full:    # seed-to-seed spread of the full model
                ax.errorbar(x[full], [vals[i] for i in full], yerr=seed_std(arch), fmt="none", ecolor=viz.INK,
                            capsize=2.5, lw=0.9)
        ax.set_xticks(range(len(items)), [n for n, _ in items], fontsize=7)
        ax.set_title(title, fontsize=8.5, loc="left"); viz.clean_axes(ax)
    axs[0].set_ylabel("P95 |dEPE| (nm)"); axs[0].legend(fontsize=7)
    frac = [(k, f) for k, f in (("unet_film_S1_f10", 0.1), ("unet_film_S1_f25", 0.25), ("unet_film_S1_f50", 0.5),
                                ("unet_film_S1", 1.0)) if k in sur]
    if frac:
        n = [f * 7000 for _, f in frac]
        p95 = [sur[k]["S1_test"]["overall"]["depe_p95"] for k, _ in frac]
        mean = [sur[k]["S1_test"]["overall"]["depe_mean"] for k, _ in frac]
        axs[4].plot(n, p95, "o-", color=viz.INK2, label="P95")
        axs[4].plot(n, mean, "s--", color=viz.ORANGE, label="mean")
        if frac[-1][0] == "unet_film_S1":
            axs[4].errorbar([n[-1]], [p95[-1]], yerr=seed_std("unet"), fmt="none", ecolor=viz.INK, capsize=2.5, lw=0.9)
            axs[4].errorbar([n[-1]], [mean[-1]], yerr=seed_std("unet", "depe_mean"), fmt="none", ecolor=viz.INK,
                            capsize=2.5, lw=0.9)
        axs[4].set_xscale("log"); axs[4].set_xlabel("Training clips (U-Net)"); axs[4].legend(fontsize=7)
        axs[4].set_title("Data efficiency", fontsize=8.5, loc="left"); viz.clean_axes(axs[4])
    fig.tight_layout()
    viz.savefig(fig, OUT / "fig_ablation.png")


def fig_speed(sur, speed):
    pts = [("numpy_reference_cached_pupils", None, "Abbe, NumPy reference", viz.INK, "D"),
           ("torch_abbe_batched", None, "Abbe, batched band-limited", viz.INK2, "D"),
           ("socs8_batched", "socs8", "SOCS K=8", viz.GREEN, "s"), ("socs24_batched", "socs24", "SOCS K=24", viz.GREEN, "^"),
           ("gauss_S1", "gauss_S1", "B1 Gaussian", viz.ORANGE, "o"), ("cnn_S1", "cnn_S1", "B2 CNN", viz.GOLD, "o"),
           ("unet_film_S1", "unet_film_S1", "U-Net-FiLM", viz.BLUE, "o"), ("fno_film_S1", "fno_film_S1", "FNO-FiLM", viz.PURPLE, "o")]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for key, mk, label, col, marker in pts:
        if key not in speed:
            continue
        err = sur[mk]["S1_test"]["overall"]["depe_p95"] if mk and mk in sur else 0.02
        ax.scatter(speed[key], err, color=col, marker=marker, s=40, zorder=3)
        ax.annotate(label, (speed[key], err), xytext=(5, 3), textcoords="offset points", fontsize=7, color=col)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Time per clip per focus condition (ms, CPU)"); ax.set_ylabel("P95 |dEPE| vs Abbe (nm)")
    ax.set_title("Speed-accuracy trade-off (exact Abbe plotted at 0.02 nm)", loc="left", fontsize=9)
    viz.clean_axes(ax)
    viz.savefig(fig, OUT / "fig_speed.png")


def fig_hotspots(hs, scores):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    names = [("drc", "DRC rule", viz.ORANGE), ("logistic", "Logistic (features)", viz.GOLD), ("cnn", "CNN (mask)", viz.PURPLE),
             ("surrogate_unet", "U-Net surrogate + rule", viz.GREEN), ("surrogate", "FNO surrogate + rule", viz.BLUE)]
    for ax, split in zip(axs, ("S1", "S2")):
        y = scores[f"{split}_y"].astype(bool)
        for key, label, col in names:
            if f"{split}_{key}" not in scores:
                continue
            p, r = evaluate.pr_curve(y, scores[f"{split}_{key}"])
            ap = evaluate.classification(y, scores[f"{split}_{key}"])["pr_auc"]
            ax.plot(r, p, color=col, lw=1.6, label=f"{label} (AP {ap:.2f})")
        nom = hs[split]["nominal_only_sim"]
        ax.scatter(nom["recall"], nom["precision"], color=viz.RED, marker="x", s=40, zorder=4,
                   label="Nominal-only simulation")
        d = hs[split]["surrogate_rule"]["decision"]
        ax.scatter(d["recall"], d["precision"], color=viz.BLUE, marker="o", s=30, zorder=4)
        ax.set_xlabel("Recall (1 - escape rate)"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02)
        ax.set_title("(a) S1: held-out clips" if split == "S1" else "(b) S2: unseen families F3, F5", loc="left", fontsize=9)
        ax.legend(fontsize=6.8, loc="lower left"); viz.clean_axes(ax)
    fig.tight_layout()
    viz.savefig(fig, OUT / "fig_hotspots.png")


def fig_opc(opc_res, opc_ex):
    methods = [("none", "No OPC"), ("rule", "Rule table"), ("ilt_nominal", "ILT, nominal"), ("ilt_pw", "ILT, PW-aware"),
               ("learned", "Learned (1 pass)"), ("learned_refine", "Learned + refine")]
    methods = [(k, n) for k, n in methods if k in opc_res]
    S = sim.Simulator(n_out=32)
    fig = plt.figure(figsize=(11.5, 4.7))
    gs = fig.add_gridspec(2, len(methods), height_ratios=[0.55, 1.0], hspace=0.3, wspace=0.08)
    j = 1  # one example clip (line-end family)
    t = opc_ex["target"][j]
    ys, xs = np.nonzero(t)
    lo = (max(ys.min() - 6, 0) * C.DX, max(xs.min() - 6, 0) * C.DX)
    hi = (min(ys.max() + 7, C.N) * C.DX, min(xs.max() + 7, C.N) * C.DX)
    for c, (k, n) in enumerate(methods):
        ax = fig.add_subplot(gs[0, c])
        m = opc_ex[k][j]
        ax.imshow(m, cmap=viz.MASK_CMAP, extent=viz.EXTENT, vmin=0, vmax=1, interpolation="nearest")
        lat = {z: sim.resist_latent(S.aerial(m.astype(np.float32), z)[0].numpy(), 256) for z in (0.0, 60.0)}
        viz.contour(ax, np.kron(t, np.ones((2, 2))).astype(float), 0.5, viz.INK, lw=0.8, ls=":")
        viz.contour(ax, lat[0.0], TH, viz.BLUE)
        viz.contour(ax, lat[60.0], TH / 0.95, viz.ORANGE)
        ax.set_xlim(lo[1], hi[1]); ax.set_ylim(hi[0], lo[0])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{n}\nEPE {opc_res[k]['epe_mean']:.1f} nm", fontsize=8, loc="left")
    ax = fig.add_subplot(gs[1, :])
    x = np.arange(len(methods))
    vals = [[opc_res[k]["epe_mean"] for k, _ in methods], [opc_res[k]["pv_band_nm2"] / 1000 for k, _ in methods],
            [100 * opc_res[k]["pw_defect_rate"] for k, _ in methods]]
    for v, off, col, lab in zip(vals, (-0.27, 0, 0.27), (viz.BLUE, viz.ORANGE, viz.RED),
                                ("mean |EPE| at nominal (nm)", "PV band (1000 nm^2)", "clips with a PW defect (%)")):
        ax.bar(x + off, v, 0.27, color=col, label=lab)
    top = max(max(v) for v in vals)
    for xi, (k, _) in zip(x, methods):
        t_ms = 1e3 * opc_res[k]["seconds_per_clip"]
        ax.text(xi, top * 1.08, f"{t_ms:.0f} ms/clip" if t_ms >= 1 else f"{t_ms:.1f} ms/clip", ha="center",
                fontsize=7.5, color=viz.INK2)
    ax.set_ylim(0, top * 1.2)
    ax.set_xticks(x, [n for _, n in methods])
    ax.legend(fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    viz.clean_axes(ax)
    viz.savefig(fig, OUT / "fig_opc.png")


def fig_failures(ds, sur, ex):
    if "gallery_clip" not in ex:
        return
    n = 6
    fig, axs = plt.subplots(2, n, figsize=(11, 4.0))
    for c in range(n):
        clip, z = int(ex["gallery_clip"][c]), float(ex["gallery_focus"][c])
        ls, lp = sim.resist_latent(ex["gallery_sim"][c], 256), sim.resist_latent(ex["gallery_pred"][c], 256)
        viz.overlay(axs[0, c], ds.masks[clip], [(ls, 1.0, TH, viz.INK, "-"), (lp, 1.0, TH, viz.BLUE, "--")])
        axs[0, c].set_title(f"{C.FAMILIES[ds.family[clip]].split(' ')[0]}  z={z:.0f} nm\nmax |dEPE| "
                            f"{ex['gallery_max_depe'][c]:.1f} nm", fontsize=7.5, loc="left")
        err = sim.fourier_resample(ex["gallery_pred"][c] - ex["gallery_sim"][c], 256)
        viz.show_image(axs[1, c], err, cmap="RdBu_r", vmin=-0.06, vmax=0.06)
        viz.contour(axs[1, c], ls, TH, viz.INK, lw=0.7)
        for a in axs[:, c]:
            a.set_xticks([]); a.set_yticks([])
    axs[0, 0].set_ylabel("sim (solid) vs FNO (dashed)", fontsize=7.5)
    axs[1, 0].set_ylabel("aerial error (FNO - sim)", fontsize=7.5)
    fig.tight_layout()
    viz.savefig(fig, OUT / "fig_failures.png")


def impact(sur, speed, hs, opc_res):
    """Engineering-impact estimates; every assumption is explicit and every rate is measured."""
    die_mm2, clip_um2 = 100.0, (C.N * C.DX / 1000) ** 2
    clips = die_mm2 * 1e6 / clip_um2
    n_focus = len(C.PW_FOCUS)
    out = dict(assumptions=dict(layer_area_mm2=die_mm2, clip_area_um2=clip_um2, clips_per_layer=clips,
                                focus_conditions_per_clip=n_focus,
                                note="dose corners are analytic (no extra imaging); timings are single-desktop CPU"))
    cpu_h = {}
    for k, label in (("numpy_reference_cached_pupils", "Abbe NumPy reference"), ("torch_abbe_batched", "Abbe batched"),
                     ("socs24_batched", "SOCS K=24"), ("unet_film_S1", "U-Net surrogate"), ("fno_film_S1", "FNO surrogate")):
        if speed and k in speed:
            cpu_h[label] = clips * n_focus * speed[k] / 1e3 / 3600
    if hs:
        cost = hs["cost_per_clip"]
        cpu_h["Full PW sweep, batched sim. + topology check"] = clips * cost["simulator_sweep_torch_ms"] / 1e3 / 3600
        cpu_h["Hotspot CNN screen (1 pass)"] = clips * cost["cnn_ms"] / 1e3 / 3600
        out["pw_verification_cpu_hours_per_layer"] = cpu_h
        for split in ("S1", "S2"):
            r = hs[split]
            rate = r["hotspot_rate_test"]
            rows = {}
            for name, dec in (("nominal-only simulation", r["nominal_only_sim"]), ("DRC rule", r["drc_rule"]["decision"]),
                              ("logistic", r["logistic"]["decision"]), ("CNN @ 95% val recall", r["cnn"]["decision"]),
                              ("surrogate + rule", r["surrogate_rule"]["decision"])):
                rows[name] = dict(escapes_per_10k_clips=1e4 * rate * dec["escape_rate"],
                                  false_alarms_per_10k_clips=1e4 * (1 - rate) * dec["false_alarm_rate"],
                                  flagged_fraction=rate * dec["recall"] + (1 - rate) * dec["false_alarm_rate"])
            out[f"hotspot_{split}"] = rows
        d = hs["S1"]["cnn"]["decision"]
        rate = hs["S1"]["hotspot_rate_test"]
        flagged = rate * d["recall"] + (1 - rate) * d["false_alarm_rate"]
        out["screen_then_verify"] = dict(
            flagged_fraction=flagged,
            cpu_hours=clips * (cost["cnn_ms"] + flagged * cost["simulator_sweep_torch_ms"]) / 1e3 / 3600,
            full_sweep_cpu_hours=clips * cost["simulator_sweep_torch_ms"] / 1e3 / 3600,
            escapes_per_10k=1e4 * rate * d["escape_rate"])
    if opc_res:
        out["opc_cpu_hours_per_layer"] = {k: clips * opc_res[k]["seconds_per_clip"] / 3600
                                         for k in ("rule", "ilt_pw", "learned", "learned_refine") if k in opc_res}
    (OUT / "impact.json").write_text(json.dumps(out, indent=2))
    return out


def make_figures(ds):
    sur, speed, hs, opc_res = (load_json(EVAL / n) for n in ("surrogates.json", "speed.json", "hotspots.json", "opc.json"))
    ex, scores, opc_ex = (load_npz(EVAL / n) for n in ("examples_taskA.npz", "hotspot_scores.npz", "opc_examples.npz"))
    fig_workflow()
    fig_dataset(ds)
    if sur:
        fig_accuracy(sur); fig_ood(sur); fig_ablation(sur)
        if ex is not None:
            fig_examples(ds, ex); fig_failures(ds, sur, ex)
        if speed:
            fig_speed(sur, speed)
    if hs and scores is not None:
        fig_hotspots(hs, scores)
    if opc_res and opc_ex is not None:
        fig_opc(opc_res, opc_ex)
    print(json.dumps(impact(sur, speed, hs, opc_res), indent=1)[:2500])


# ==============================================================================================
# README summary (summary_table.md)
# ==============================================================================================
def get(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{nd}f}"


def pct(x, nd=1):
    return fmt(None if x is None else 100 * x, nd)


def write_summary_md():
    """Markdown 'results at a glance' table for the README."""
    sur, speed, hs, opc = (load_json(EVAL / n) for n in ("surrogates.json", "speed.json", "hotspots.json", "opc.json"))
    fno = get(sur, "fno_film_S1", "S1_test", "overall", default={})
    s1, s2 = hs.get("S1", {}), hs.get("S2", {})
    fno_hs = get(s1, "surrogate_rule", "decision", default={})
    t_fno, t_uncached = speed.get("fno_film_S1"), speed.get("numpy_reference_uncached")
    uncached_x = fmt(t_uncached / t_fno, 0) if t_uncached and t_fno else "--"
    t_ilt, t_learned = get(opc, "ilt_pw", "seconds_per_clip"), get(opc, "learned", "seconds_per_clip")
    learned_ms = fmt(None if t_learned is None else 1e3 * t_learned, 1)
    sp = opc.get("speedup_learned_vs_ilt_pw")
    opc_speedup = "--" if sp is None else f"{sp:,.0f}"

    def mean_p95(run):  # |dEPE| vs the simulator (nm), held-out clips, all focus levels
        o = get(sur, run, "S1_test", "overall", default={})
        return f"{fmt(o.get('depe_mean'))} / {fmt(o.get('depe_p95'))}"

    def p95(run, *keys):
        return fmt(get(sur, run, *keys, "depe_p95"))

    def ms(key):
        v = speed.get(key)
        return fmt(v, 1 if (v or 0) >= 10 else 2 if (v or 0) >= 0.1 else 3)

    def pr_auc(detector):
        return f"{fmt(get(s1, detector, 'pr_auc'), 3)} / {fmt(get(s2, detector, 'pr_auc'), 3)}"

    def epe(k):
        return fmt(get(opc, k, "epe_mean"))

    def pw_defects(k):
        return pct(get(opc, k, "pw_defect_rate"), 0)

    rows = [
        ("RQ1 accuracy", "FNO-FiLM vs simulator, 1,500 held-out clips x 7 focus levels",
         f"mean / P95 / P99 abs dEPE = {mean_p95('fno_film_S1')} / {fmt(fno.get('depe_p99'))} nm; "
         f"IoU {fmt(fno.get('iou'), 3)}; {pct(fno.get('within_2nm'))} % of edge sites within 2 nm "
         f"(U-Net {mean_p95('unet_film_S1')} nm, Gaussian baseline {mean_p95('gauss_S1')} nm, "
         f"SOCS K=24 {mean_p95('socs24')} nm)"),
        ("RQ1 speed", "ms per clip per focus condition, CPU, batch 256",
         f"FNO {ms('fno_film_S1')} vs NumPy reference {ms('numpy_reference_cached_pupils')} "
         f"({fmt(get(speed, 'speedup_vs_numpy_reference', 'fno_film_S1'), 0)}x) / uncached "
         f"{ms('numpy_reference_uncached')} ({uncached_x}x); batched band-limited Abbe {ms('torch_abbe_batched')} "
         f"(ratio {fmt(get(speed, 'speedup_vs_torch_abbe', 'fno_film_S1'), 1)}); SOCS K=24 {ms('socs24_batched')}"),
        ("RQ2 unseen families", "P95 abs dEPE on F3+F5 clips",
         f"FNO trained on all families {p95('fno_film_S1', 'F3F5_subset', 'overall')} nm; "
         f"size-matched S2c {p95('fno_film_S2c', 'F3F5_subset', 'overall')} nm; "
         f"F1/F2/F4 only (S2) {p95('fno_film_S2', 'F3F5_subset', 'overall')} nm"),
        ("RQ2 focus extrapolation", "P95 abs dEPE at 90 nm defocus",
         f"trained up to 90 nm {p95('fno_film_S1', 'S1_test', 'by_focus', '90')} nm vs trained only up to 45 nm "
         f"{p95('fno_film_S3', 'S1_test', 'by_focus', '90')} nm"),
        ("RQ3 hotspots", "escape rate / false-alarm rate, PR-AUC (S1 / unseen S2)",
         f"nominal-only check misses {pct(get(s1, 'nominal_only_sim', 'escape_rate'))} %; "
         f"FNO surrogate + rule {pct(fno_hs.get('escape_rate'))} % / {pct(fno_hs.get('false_alarm_rate'))} %, "
         f"PR-AUC {pr_auc('surrogate_rule')}; CNN PR-AUC {pr_auc('cnn')}; DRC rule {pr_auc('drc_rule')}"),
        ("RQ4 mask correction", "mean EPE to target (nm), PW-defect clips, time per clip",
         f"no OPC {epe('none')} ({pw_defects('none')} %); rule {epe('rule')} ({pw_defects('rule')} %); "
         f"PW-aware ILT {epe('ilt_pw')} ({pw_defects('ilt_pw')} %, {fmt(t_ilt, 2)} s); "
         f"learned OPC {epe('learned')} ({pw_defects('learned')} %, {learned_ms} ms, {opc_speedup}x faster); "
         f"learned + 20 it. {epe('learned_refine')}"),
    ]
    lines = ["| Question | Measured as | Result |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
    (OUT / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    print("[1/2] figures and engineering impact", flush=True)
    make_figures(data.Dataset())
    print("[2/2] README summary", flush=True)
    write_summary_md()
