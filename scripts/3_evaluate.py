"""Stage 3 - evaluate every model against the physics simulator (CRISP-DM evaluation).

  Task A  forward surrogates on 1,500 held-out clips: aerial RMSE, printed IoU and |dEPE| = |EPE_model - EPE_sim|
          (nm) at edge sites, by focus / dose / family / edge type; seed spread, failure gallery, topology-margin
          analysis and the speed benchmark
  Task B  process-window hotspot detection on held-out clips (S1) and never-seen layout families (S2):
          nominal-only control, DRC rule, logistic regression, CNN classifier, surrogate + rule; cost per clip
  Task C  mask correction on 100 held-out targets, signed off with the full Abbe simulator: no OPC, rule table,
          ILT (nominal / process-window aware), learned OPC (one pass / + 20 ILT iterations); time per clip

Usage:  python scripts/3_evaluate.py                  # all tasks (Task A skips models already in surrogates.json)
        python scripts/3_evaluate.py --task B C       # selected tasks
        python scripts/3_evaluate.py --timing-only    # only re-measure the timings (use an idle machine)
Output: results/3_evaluate/: surrogates.json, speed.json, examples_taskA.npz, hotspots.json, hotspot_scores.npz,
        opc.json, opc_examples.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import ndimage  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from litho import config as C, data_gen as data, evaluation as evaluate, mask_correction as opc, models  # noqa: E402
from litho import simulator as sim  # noqa: E402

M = C.EVAL_DIR


# ==============================================================================================
# Task A - forward surrogates vs. simulator
# ==============================================================================================
DOSES3 = (0.95, 1.00, 1.05)
HEADLINE = {"unet_film_S1", "fno_film_S1"}
GALLERY_MODEL = "fno_film_S1"
SURROGATE_RUNS = ["gauss_S1", "cnn_S1", "unet_film_S1", "fno_film_S1", "unet_film_S1_seed1", "unet_film_S1_seed2",
                  "fno_film_S1_seed1", "fno_film_S1_seed2", "unet_nocond_S1", "unet_channel_S1", "unet_nobl_S1",
                  "unet_contour_S1", "unet_resist_S1", "fno_nocond_S1", "fno_nobl_S1", "fno_resist_S1",
                  "unet_film_S1_f10", "unet_film_S1_f25", "unet_film_S1_f50", "unet_film_S2c", "unet_film_S2",
                  "fno_film_S2c", "fno_film_S2", "unet_film_S3", "fno_film_S3"]


def ready(name):
    p = C.CKPT_DIR / f"{name}.pt"
    return p.exists() and p.stat().st_size > 0      # empty file = run still in progress


def require(task, names):
    """Stop with the training command to run instead of a FileNotFoundError deep inside torch.load."""
    missing = [n for n in names if not ready(n)]
    if missing:
        runs = dict.fromkeys("hotspot" if n.startswith("hotspot_cnn_") else n for n in missing)   # 2_train run names
        raise SystemExit(f"Task {task} needs the checkpoint(s) {', '.join(missing)}: "
                         f"python scripts/2_train.py --only {' '.join(runs)}")


def socs_fn(ds, sim32, k):
    return lambda ii, z: sim32.aerial_socs(torch.as_tensor(ds.masks[ii], dtype=torch.float32), z, k).numpy()


def task_a(ds, SP, force=False):
    test, s2_test = SP["S1"]["test"], SP["S2"]["test"]
    s2_set = set(s2_test.tolist())
    all_f = list(range(len(ds.focus_levels)))
    sim32 = sim.Simulator(n_out=32)
    bl = ds.mask_bl
    t_start = time.time()
    print(f"[Task A] S1 test clips: {len(test)}, S2 test clips: {len(s2_test)}", flush=True)
    sites = evaluate.sites_for(ds, test)
    ref_cache = {}

    def nn_fn(model, cfg):
        if cfg.get("target") == "resist":
            return lambda ii, z, d: models.predict(model, cfg, bl[ii], z, d)
        return lambda ii, z: models.predict(model, cfg, bl[ii], z)

    def run(name, fn, doses=(1.0,), logits=False, keep=False):
        t0 = time.time()
        recs = evaluate.compare(fn, ds, test, all_f, sites, ref_cache, doses=doses, logits=logits)
        s1 = evaluate.summarize(recs, ds)
        s2 = evaluate.summarize([r for r in recs if r["clip"] in s2_set], ds)
        print(f"  {name:22s} |dEPE| mean {s1['overall']['depe_mean']:.3f} P95 {s1['overall']['depe_p95']:.3f} "
              f"max {s1['overall']['depe_max']:.1f} nm  RMSE {s1['overall']['rmse']:.4f}  ({time.time() - t0:.0f} s)",
              flush=True)
        return dict(S1_test=s1, F3F5_subset=s2), (recs if keep else None)

    out_json = M / "surrogates.json"
    results = {} if force or not out_json.exists() else json.loads(out_json.read_text())
    kept = {}
    # engineering references (fast physics: truncated Hopkins/SOCS)
    for k in (8, 24):
        if f"socs{k}" not in results:
            results[f"socs{k}"], _ = run(f"socs{k}", socs_fn(ds, sim32, k))
            out_json.write_text(json.dumps(results, indent=2))
    # trained models
    for name in SURROGATE_RUNS:
        if not ready(name):
            print(f"  {name}: checkpoint missing or still training, skipped")
            continue
        if name in results and name != GALLERY_MODEL:
            continue
        model, cfg, info = models.load(name)
        resist = cfg.get("target") == "resist"
        doses = DOSES3 if (name in HEADLINE or resist) else (1.0,)
        res, recs = run(name, nn_fn(model, cfg), doses=doses, logits=resist, keep=name == GALLERY_MODEL)
        res["params"], res["train_seconds"], res["cfg"] = info["params"], info["seconds"], cfg
        results[name] = res
        out_json.write_text(json.dumps(results, indent=2))
        if recs is not None:
            kept[name] = recs

    # seed variability of the headline models (nominal dose: the extra seeds are evaluated at nominal dose only)
    for arch in ("unet", "fno"):
        seeds = [results[n]["S1_test"]["by_dose"]["1"] for n in (f"{arch}_film_S1", f"{arch}_film_S1_seed1",
                                                                 f"{arch}_film_S1_seed2") if n in results]
        results[f"{arch}_film_S1_seed_stats"] = {
            k: dict(mean=float(np.mean([s[k] for s in seeds])),
                    std=float(np.std([s[k] for s in seeds], ddof=1)) if len(seeds) > 1 else 0.0, n=len(seeds))
            for k in ("depe_mean", "depe_p95", "rmse", "iou")}

    # failure gallery: worst (clip, focus) records of the headline model
    examples = {}
    if GALLERY_MODEL in kept:
        recs = [r for r in kept[GALLERY_MODEL] if r["dose"] == 1.0]
        worst = np.argsort(evaluate.per_clip_max(recs))[::-1]
        gal, seen = [], set()
        for j in worst:
            if recs[j]["clip"] in seen:
                continue
            seen.add(recs[j]["clip"])
            gal.append(j)
            if len(gal) == 10:
                break
        model, cfg, _ = models.load(GALLERY_MODEL)
        g_clip = np.array([recs[j]["clip"] for j in gal])
        g_focus = np.array([recs[j]["focus"] for j in gal])
        examples.update(gallery_clip=g_clip, gallery_focus=g_focus,
                        gallery_max_depe=np.array([np.abs(recs[j]["depe"][recs[j]["kind"] != 2]).max() for j in gal]),
                        gallery_pred=np.stack([models.predict(model, cfg, bl[[c]], z)[0] for c, z in zip(g_clip, g_focus)]),
                        gallery_sim=np.stack([ds.aerial[c, ds.focus_levels.index(z)] for c, z in zip(g_clip, g_focus)]))
        results["failure_gallery"] = [dict(clip=int(c), family=C.FAMILIES[int(ds.family[c])], focus=float(z),
                                           max_depe_nm=float(m), hotspot=bool(ds.hotspot[c]))
                                      for c, z, m in zip(g_clip, g_focus, examples["gallery_max_depe"])]
        results["failure_gallery_model"] = GALLERY_MODEL
        # how are the per-site errors distributed?
        d_all = np.concatenate([np.abs(r["depe"][r["kind"] != 2]) for r in recs])
        results[f"{GALLERY_MODEL}_error_hist"] = dict(edges=[0, 0.25, 0.5, 1, 2, 4, 8, 16, 80],
                                                      counts=np.histogram(d_all, [0, 0.25, 0.5, 1, 2, 4, 8, 16, 80])[0].tolist())
        # sites near the 80 nm saturation limit of the +/-40 nm edge search: how much do they move the statistics?
        a = np.concatenate([np.abs(r["depe"][r["kind"] != 2]) for r in kept[GALLERY_MODEL]])
        sat = a >= 70
        results[f"{GALLERY_MODEL}_saturation"] = dict(
            note="sites with |dEPE| >= 70 nm (both EPEs near opposite ends of the +/-40 nm search window); all doses",
            share_sites=float(sat.mean()), mean_all=float(a.mean()), mean_without=float(a[~sat].mean()),
            p95_all=float(np.percentile(a, 95)), p95_without=float(np.percentile(a[~sat], 95)))
        # failure mechanism: worst-case error vs. topology margin = smallest relative dose change (1-15 %) that
        # changes the number of printed components in the simulator's image (0.2 = no change within 15 %)
        th = sim.anchored_threshold()

        def topo_margin(clip, z):
            lat = sim.resist_latent(ds.aerial[clip, ds.focus_levels.index(z)], C.N)
            n0 = ndimage.label(lat > th)[1]
            for s in np.arange(1, 16) * 0.01:
                if ndimage.label((1 + s) * lat > th)[1] != n0 or ndimage.label((1 - s) * lat > th)[1] != n0:
                    return float(s)
            return 0.2

        margin = np.array([topo_margin(r["clip"], r["focus"]) for r in recs])
        worst_rec = evaluate.per_clip_max(recs)
        edges = [0.0, 0.015, 0.03, 0.06, 0.1, 0.2]
        bins = np.clip(np.digitize(margin, edges, right=True) - 1, 0, len(edges) - 2)
        results[f"{GALLERY_MODEL}_margin_analysis"] = dict(
            note="topology margin = smallest relative dose change that changes the printed component count (sim); "
                 "worst = max |dEPE| over non-corner sites of a (clip, focus) record at nominal dose",
            edges=edges, n=[int((bins == b).sum()) for b in range(len(edges) - 1)],
            median_worst_depe=[float(np.median(worst_rec[bins == b])) if (bins == b).any() else None
                               for b in range(len(edges) - 1)],
            frac_worst_gt_10nm=[float(np.mean(worst_rec[bins == b] > 10)) if (bins == b).any() else None
                                for b in range(len(edges) - 1)],
            share_all_records_margin_le_6pct=float(np.mean(margin <= 0.06)),
            share_worst_gt_10nm_with_margin_le_6pct=float(np.mean(margin[worst_rec > 10] <= 0.06))
            if (worst_rec > 10).any() else None)
        for g in results["failure_gallery"]:
            g["topology_margin_pct"] = 100 * topo_margin(g["clip"], g["focus"])

    # one typical test clip per family for the qualitative figures: the clip whose mean |dEPE| (headline model,
    # nominal dose, all focus levels) is the median of its family
    if GALLERY_MODEL in kept:
        clip_err = {}
        for r in kept[GALLERY_MODEL]:
            if r["dose"] == 1.0:
                clip_err.setdefault(r["clip"], []).append(np.abs(r["depe"][r["kind"] != 2]))
        clip_mean = {c: float(np.concatenate(v).mean()) for c, v in clip_err.items()}
        ex_clip = []
        for f in range(len(C.FAMILIES)):
            cands = [int(c) for c in test if ds.family[c] == f]
            ex_clip.append(cands[int(np.argsort([clip_mean[c] for c in cands])[len(cands) // 2])])
        ex_clip = np.array(ex_clip)
    else:
        rng = np.random.default_rng(0)
        ex_clip = np.array([rng.choice(test[ds.family[test] == f]) for f in range(len(C.FAMILIES))])
    examples["example_clip"] = ex_clip
    for name in ("unet_film_S1", "fno_film_S1", "cnn_S1", "gauss_S1"):
        if name in results:
            model, cfg, _ = models.load(name)
            examples[f"example_{name}"] = np.stack([models.predict(model, cfg, bl[ex_clip], z) for z in ds.focus_levels], 1)
    examples["example_sim"] = ds.aerial[ex_clip]
    examples["example_socs8"] = np.stack([socs_fn(ds, sim32, 8)(ex_clip, z) for z in ds.focus_levels], 1)
    np.savez_compressed(M / "examples_taskA.npz", **examples)
    results["evaluated_in_seconds"] = time.time() - t_start
    out_json.write_text(json.dumps(results, indent=2))
    benchmark_speed(ds, SP)


def benchmark_speed(ds, SP):
    """Median wall-clock per clip per focus condition (warm-up excluded), batch 256."""
    print("[Task A] speed benchmark ...", flush=True)
    test, bl, sim32 = SP["S1"]["test"], ds.mask_bl, sim.Simulator(n_out=32)
    B = 256
    xb = torch.as_tensor(ds.masks[test[:B]], dtype=torch.float32)
    blb = bl[test[:B]]
    speed = {}
    masks_np = ds.masks[test[:5]].astype(np.float64)
    fr = np.fft.fftfreq(C.N, d=C.DX)
    fx, fy = np.meshgrid(fr, fr)
    a = C.NA / C.WAVELENGTH
    cached = [sim.pupil(fx + u * a, fy + v * a, 30.0) for u, v in zip(sim32.sx, sim32.sy)]
    speed["numpy_reference_uncached"] = evaluate.timed(lambda: sim.aerial_image_np(masks_np[0], 30.0), repeats=3) * 1e3
    speed["numpy_reference_cached_pupils"] = evaluate.timed(
        lambda: [sim.aerial_image_np(m, 30.0, pupils=cached) for m in masks_np], repeats=3) / len(masks_np) * 1e3
    with torch.no_grad():
        speed["torch_abbe_batched"] = evaluate.timed(lambda: sim32.aerial(xb, 30.0), repeats=7) / B * 1e3
        for k in (8, 24):
            speed[f"socs{k}_batched"] = evaluate.timed(lambda: sim32.aerial_socs(xb, 30.0, k), repeats=7) / B * 1e3
    for name in ("gauss_S1", "cnn_S1", "unet_film_S1", "fno_film_S1", "unet_resist_S1", "fno_resist_S1"):
        if ready(name):
            model, cfg, _ = models.load(name)
            args = (model, cfg, blb, 30.0) + ((1.0,) if cfg.get("target") == "resist" else ())
            speed[name] = evaluate.timed(lambda: models.predict(*args, batch=B), repeats=7) / B * 1e3
    speed["post_resist_latent_256"] = evaluate.timed(lambda: evaluate.latent256(ds.aerial[test[:B], 2])) / B * 1e3
    speed["threads"] = torch.get_num_threads()
    speed["batch"] = B
    speed["note"] = "ms per clip per focus condition; dose is analytic (no extra imaging); median of repeats"
    ref = speed["numpy_reference_cached_pupils"]
    skip = ("post_resist_latent_256",)
    speed["speedup_vs_numpy_reference"] = {k: ref / v for k, v in speed.items() if isinstance(v, float) and k not in skip}
    speed["speedup_vs_torch_abbe"] = {k: speed["torch_abbe_batched"] / v for k, v in speed.items()
                                      if isinstance(v, float) and k not in skip}
    (M / "speed.json").write_text(json.dumps(speed, indent=2))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in speed.items()
                      if not isinstance(v, dict)}, indent=1))


# ==============================================================================================
# Task B - process-window hotspot detection
#   simulator sweep    ground truth: Abbe imaging at 3 focus x 3 dose corners + topology rule (cost only)
#   nominal-only       control: simulate only nominal dose/focus (the usual shortcut) -> PW escapes
#   DRC rule           engineering reference: calibrated min width / min space / min area limits
#   logistic           simple model on 8 geometric layout features
#   CNN                direct classifier on the mask (black box)
#   surrogate + rule   FNO (and U-Net) surrogate at the PW focus levels + analytic resist + the same topology rule
# ==============================================================================================
EXT_FOCUS = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0)
EXT_DOSE = (0.90, 0.925, 0.95, 0.975, 1.00, 1.025, 1.05, 1.075, 1.10)
IN_WIN = np.array([[z in C.PW_FOCUS and d in C.PW_DOSES for d in EXT_DOSE] for z in EXT_FOCUS])


def sweep_score(masks, aerial_by_focus):
    """10 x (# failing in-window corners) + (# failing out-of-window conditions on the extended grid).

    score >= 10  <=>  a defect inside the process window (the label rule); the remainder ranks margin.
    aerial_by_focus: (n, len(EXT_FOCUS), 32, 32)
    """
    th = sim.anchored_threshold()
    lat = sim.resist_latent(torch.as_tensor(aerial_by_focus.reshape(-1, 32, 32)), C.N).numpy()
    lat = lat.reshape(len(masks), len(EXT_FOCUS), C.N, C.N)
    scores, nominal = np.zeros(len(masks)), np.zeros(len(masks), bool)
    for i, m in enumerate(masks):
        fail = np.array([[data.defects(m, d * lat[i, j] > th).any() for d in EXT_DOSE]
                         for j in range(len(EXT_FOCUS))])
        scores[i] = 10 * (fail & IN_WIN).sum() + (fail & ~IN_WIN).sum()
        nominal[i] = fail[0, EXT_DOSE.index(1.0)]
    return scores, nominal


def operating_point(y_val, s_val, recall=0.95):
    """Highest threshold whose validation recall >= target (threshold picked without test data)."""
    order = np.sort(np.unique(s_val))[::-1]
    for t in order:
        if (s_val[y_val] >= t).mean() >= recall:
            return float(t)
    return float(order[-1])


def measure_cost(ds, SP):
    """Wall-clock per clip of each detector (ms); process-window sweep = 3 focus x 3 dose corners."""
    te = SP["S1"]["test"][:256]
    th = sim.anchored_threshold()
    xb = torch.as_tensor(ds.masks[te], dtype=torch.float32)
    S32 = sim.Simulator(n_out=32)
    cnn, _, _ = models.load("hotspot_cnn_S1")
    model, cfg, _ = models.load("fno_film_S1")

    def label_pw(aer):
        lat = sim.resist_latent(torch.as_tensor(aer.reshape(-1, 32, 32)), C.N).numpy().reshape(len(te), 3, C.N, C.N)
        return [[[data.defects(m, d * lat[i, j] > th).any() for d in C.PW_DOSES] for j in range(3)]
                for i, m in enumerate(ds.masks[te])]

    with torch.no_grad():
        t_img = evaluate.timed(lambda: [S32.aerial(xb, z) for z in C.PW_FOCUS], repeats=5) / len(te)
        t_nn = evaluate.timed(lambda: [models.predict(model, cfg, ds.mask_bl[te], z) for z in C.PW_FOCUS],
                              repeats=5) / len(te)
    aer = ds.aerial[te][:, [ds.focus_levels.index(z) for z in C.PW_FOCUS]]
    t_lab = evaluate.timed(lambda: label_pw(aer), repeats=1) / len(te)
    fr = np.fft.fftfreq(C.N, d=C.DX)
    fx, fy = np.meshgrid(fr, fr)
    a = C.NA / C.WAVELENGTH
    cached = {z: [sim.pupil(fx + u * a, fy + v * a, z) for u, v in zip(S32.sx, S32.sy)] for z in C.PW_FOCUS}
    masks_np = ds.masks[te[:4]].astype(np.float64)
    t_np = evaluate.timed(lambda: [sim.aerial_image_np(m, z, pupils=cached[z]) for m in masks_np for z in C.PW_FOCUS],
                          repeats=2) / len(masks_np)
    cost = dict(simulator_sweep_torch_ms=1e3 * (t_img + t_lab), simulator_sweep_numpy_reference_ms=1e3 * (t_np + t_lab),
                surrogate_rule_ms=1e3 * (t_nn + t_lab),
                cnn_ms=1e3 * evaluate.timed(lambda: models.predict_hotspot(cnn, ds, te), repeats=5) / len(te),
                drc_features_ms=1e3 * evaluate.timed(lambda: data.feature_matrix(ds.masks[te[:64]]), repeats=1) / 64,
                topology_labelling_ms=1e3 * t_lab, threads=torch.get_num_threads())
    print(json.dumps(cost, indent=1))
    return cost


def update_cost(ds, SP):
    res = json.loads((M / "hotspots.json").read_text())
    res["cost_per_clip"] = measure_cost(ds, SP)
    (M / "hotspots.json").write_text(json.dumps(res, indent=2))


def task_b(ds, SP):
    require("B", ["hotspot_cnn_S1", "hotspot_cnn_S2", "fno_film_S1", "fno_film_S2", "unet_film_S1", "unet_film_S2"])
    F = data.cached_features(ds)
    out, scores_npz = {}, {}
    for split in ("S1", "S2"):
        sp = SP[split]
        te, va, y = sp["test"], sp["val"], ds.hotspot
        res = {"n_test": int(len(te)), "hotspot_rate_test": float(y[te].mean())}
        # nominal-only simulation (control) - from the stored labels
        nom = ds.defects[te][:, C.PW_FOCUS.index(0.0), C.PW_DOSES.index(1.0)].any(-1)
        res["nominal_only_sim"] = evaluate.binary_decision(y[te], nom)
        # DRC rule + logistic regression (refit here: deterministic, seconds)
        rule = data.DRCRule().fit(F[sp["train"]], y[sp["train"]])
        s_rule = rule.score(F[te])
        res["drc_rule"] = dict(limits=dict(w=rule.w, s=rule.s, a=rule.a), **evaluate.classification(y[te], s_rule),
                               decision=evaluate.binary_decision(y[te], s_rule >= 1))
        logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        logit.fit(data.model_inputs(F[sp["train"]]), y[sp["train"]])
        s_log = logit.predict_proba(data.model_inputs(F[te]))[:, 1]
        t_log = operating_point(y[va], logit.predict_proba(data.model_inputs(F[va]))[:, 1])
        res["logistic"] = dict(**evaluate.classification(y[te], s_log), threshold=t_log,
                               decision=evaluate.binary_decision(y[te], s_log >= t_log))
        # CNN classifier
        cnn, _, _ = models.load(f"hotspot_cnn_{split}")
        s_cnn = models.predict_hotspot(cnn, ds, te)
        t_cnn = operating_point(y[va], models.predict_hotspot(cnn, ds, va))
        res["cnn"] = dict(**evaluate.classification(y[te], s_cnn), threshold=t_cnn,
                          decision=evaluate.binary_decision(y[te], s_cnn >= t_cnn))
        # surrogate + rule (surrogate trained on the same split's training families); FNO = headline, U-Net = comparison
        for key, arch in (("surrogate_rule", "fno"), ("surrogate_rule_unet", "unet")):
            sur_name = f"{arch}_film_{split}"
            model, cfg, _ = models.load(sur_name)
            t0 = time.time()
            pred = np.stack([models.predict(model, cfg, ds.mask_bl[te], z) for z in EXT_FOCUS], 1)
            s_sur, nom_sur = sweep_score(ds.masks[te], pred)
            res[key] = dict(model=sur_name, **evaluate.classification(y[te], s_sur),
                            decision=evaluate.binary_decision(y[te], s_sur >= 10), seconds=time.time() - t0)
            if key == "surrogate_rule":
                res["surrogate_nominal_only"] = evaluate.binary_decision(y[te], nom_sur)
                scores_npz[f"{split}_surrogate"] = s_sur
            else:
                scores_npz[f"{split}_surrogate_unet"] = s_sur
        s_sur = scores_npz[f"{split}_surrogate"]
        # same score from the true simulator: upper bound of the physics-structured ranking
        sim_aer = ds.aerial[te][:, [ds.focus_levels.index(z) for z in EXT_FOCUS]]
        s_sim, _ = sweep_score(ds.masks[te], sim_aer)
        res["simulator_sweep_score"] = evaluate.classification(y[te], s_sim)
        # per-family recall at each detector's operating point
        fam = ds.family[te]
        res["recall_by_family"] = {
            C.FAMILIES[f]: {name: float(dec[(fam == f) & y[te]].mean()) if ((fam == f) & y[te]).any() else None
                            for name, dec in (("nominal_only_sim", nom), ("drc_rule", s_rule >= 1),
                                              ("logistic", s_log >= t_log), ("cnn", s_cnn >= t_cnn),
                                              ("surrogate_rule", s_sur >= 10))}
            for f in np.unique(fam)}
        out[split] = res
        scores_npz.update({f"{split}_y": y[te], f"{split}_family": fam, f"{split}_drc": s_rule,
                           f"{split}_logistic": s_log, f"{split}_cnn": s_cnn, f"{split}_simulator": s_sim})
        print(f"[Task B {split}] PR-AUC  DRC {res['drc_rule']['pr_auc']:.3f}  logistic {res['logistic']['pr_auc']:.3f}  "
              f"CNN {res['cnn']['pr_auc']:.3f}  surrogate+rule {res['surrogate_rule']['pr_auc']:.3f}", flush=True)
        print(f"[Task B {split}] escape rate  nominal-only {res['nominal_only_sim']['escape_rate']:.3f}  "
              f"surrogate+rule {res['surrogate_rule']['decision']['escape_rate']:.3f}  "
              f"CNN@95% {res['cnn']['decision']['escape_rate']:.3f}", flush=True)
    out["cost_per_clip"] = measure_cost(ds, SP)
    (M / "hotspots.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(M / "hotspot_scores.npz", **scores_npz)


# ==============================================================================================
# Task C - mask correction (all masks signed off with the full 149-point Abbe simulator)
#   none            drawn mask (no correction)
#   rule            engineering reference: global bias + line-end extension, calibrated on training clips
#   ilt_nominal     pixel ILT optimizing nominal dose/focus only (control for process-window awareness)
#   ilt_pw          process-window-aware ILT (nominal + dose/focus corners), the expensive physics reference
#   learned         OPCNet: one forward pass, trained (stage 2) to reproduce ilt_pw masks on training clips
#   learned_refine  OPCNet output used as the ILT starting point for a few iterations
# ==============================================================================================
OPC_TEST_PER_FAMILY, ILT_ITERS, REFINE_ITERS = 20, 150, 20


def calibrate_rule(targets):
    """Grid-search the rule table (side bias, extra line-end extension) on training clips by the per-clip P95
    |EPE| (the tail that drives EPE-violation counts) + 40 nm per nominal defect (a rule must not create one)."""
    best = None
    for b in (-1, 0, 1):
        for e in (0, 1, 2, 3):
            m = np.stack([opc.rule_opc(t, b, e) for t in targets])
            score = np.mean([r["epe_p95"] + 40 * r["nominal_defect"] for r in opc.signoff(targets, m)])
            if best is None or score < best[0]:
                best = (score, b, e)
    return best[1], best[2]


def summarize_signoff(rows, fam):
    keys = [k for k in rows[0] if k not in ("pw_defect", "nominal_defect")]
    s = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    s["pw_defect_rate"] = float(np.mean([r["pw_defect"] for r in rows]))
    s["nominal_defect_rate"] = float(np.mean([r["nominal_defect"] for r in rows]))
    s["by_family"] = {C.FAMILIES[f]: dict(epe_mean=float(np.mean([r["epe_mean"] for r, g in zip(rows, fam) if g == f])),
                                          pw_defect_rate=float(np.mean([r["pw_defect"] for r, g in zip(rows, fam) if g == f])))
                      for f in sorted(set(fam.tolist()))}
    return s


def opc_test_clips(ds, SP):
    return data.pick_per_family(SP["S1"]["test"], ds.family, OPC_TEST_PER_FAMILY, 0)


def task_c(ds, SP):
    if not (C.CKPT_DIR / "opcnet.pt").exists():
        raise SystemExit("Task C needs the learned OPC network: python scripts/2_train.py --only opcnet")
    test = opc_test_clips(ds, SP)
    calib = data.pick_per_family(SP["S1"]["train"], ds.family, 10, 1)
    T = ds.masks[test].astype(np.float32)
    lm = opc.LithoModel()
    res, masks = {}, {}
    b, e = calibrate_rule(ds.masks[calib])
    res["rule_params"] = dict(bias_nm=b * C.DX, line_end_extension_nm=e * C.DX)
    print(f"[Task C] rule OPC: bias {b * C.DX:.0f} nm, line-end extension {e * C.DX:.0f} nm", flush=True)
    masks["none"] = T.astype(np.uint8)
    masks["rule"] = np.stack([opc.rule_opc(t, b, e) for t in ds.masks[test]])
    for name, cond in (("ilt_nominal", opc.NOMINAL_ONLY), ("ilt_pw", opc.PW_CONDITIONS)):
        masks[name] = opc.batched_ilt(T, lm, 25, iters=ILT_ITERS, conditions=cond)
    net, _, info = models.load("opcnet")
    logits = opc.learned_opc(net, T, return_logits=True)
    masks["learned"] = (logits > 0).astype(np.uint8)
    masks["learned_refine"] = opc.batched_ilt(T, lm, 25, iters=REFINE_ITERS, conditions=opc.PW_CONDITIONS,
                                              init=np.clip(logits, -4, 4))
    fam = ds.family[test]
    for name, m in masks.items():
        res[name] = summarize_signoff(opc.signoff(ds.masks[test], m), fam)
        res[name]["seconds_per_clip"] = 0.0                          # measured below by time_opc
        print(f"[Task C] {name:15s} EPE {res[name]['epe_mean']:.2f} nm  P95 {res[name]['epe_p95']:.2f}  PV band "
              f"{res[name]['pv_band_nm2']:.0f} nm^2  PW-defect rate {res[name]['pw_defect_rate']:.2f}", flush=True)
    res["opcnet_training"] = {k: v for k, v in info.items()}
    res["n_test"], res["iters"], res["refine_iters"] = int(len(test)), ILT_ITERS, REFINE_ITERS
    (M / "opc.json").write_text(json.dumps(res, indent=2))
    ex = np.array([np.flatnonzero(fam == f)[0] for f in range(len(C.FAMILIES))])
    np.savez_compressed(M / "opc_examples.npz", clip=test[ex], target=ds.masks[test[ex]],
                        **{k: v[ex] for k, v in masks.items()})
    time_opc(ds, SP)


def time_opc(ds, SP):
    """Seconds per clip of every OPC method (warm-up, best of two runs) on a quarter of the test clips."""
    res = json.loads((M / "opc.json").read_text())
    sub = ds.masks[opc_test_clips(ds, SP)[::4]].astype(np.float32)
    lm, net = opc.LithoModel(), models.load("opcnet")[0]
    rp = res["rule_params"]
    tm = {}

    def timed(fn, reps=2):
        best = float("inf")
        for _ in range(reps):
            t0 = time.time(); fn(); best = min(best, time.time() - t0)
        return best / len(sub)

    opc.batched_ilt(sub[:4], lm, 25, iters=3, conditions=opc.PW_CONDITIONS)  # warm-up (kernels, thread pool)
    opc.learned_opc(net, sub[:2])
    tm["rule"] = timed(lambda: [opc.rule_opc(t, int(rp["bias_nm"] // C.DX), int(rp["line_end_extension_nm"] // C.DX))
                                for t in sub])
    for name, cond in (("ilt_nominal", opc.NOMINAL_ONLY), ("ilt_pw", opc.PW_CONDITIONS)):
        tm[name] = timed(lambda: opc.batched_ilt(sub, lm, 25, iters=ILT_ITERS, conditions=cond))
    tm["learned"] = timed(lambda: opc.learned_opc(net, sub, return_logits=True))
    lg = opc.learned_opc(net, sub, return_logits=True)
    tm["learned_refine"] = tm["learned"] + timed(
        lambda: opc.batched_ilt(sub, lm, 25, iters=REFINE_ITERS, conditions=opc.PW_CONDITIONS, init=np.clip(lg, -4, 4)))
    for k, v in tm.items():
        res[k]["seconds_per_clip"] = v
    res["speedup_learned_vs_ilt_pw"] = tm["ilt_pw"] / tm["learned"]
    res["speedup_refine_vs_ilt_pw"] = tm["ilt_pw"] / tm["learned_refine"]
    res["timing_note"] = f"re-timed on {len(sub)} clips, {torch.get_num_threads()} threads, idle machine"
    (M / "opc.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(tm, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    ap.add_argument("--timing-only", action="store_true",
                    help="only re-measure the timings of the selected tasks (use an idle machine)")
    ap.add_argument("--force", action="store_true", help="Task A: re-evaluate models already in surrogates.json")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    C.ensure_dirs()
    ds = data.Dataset()
    SP = data.splits(ds)
    if a.timing_only:
        jobs = dict(A=benchmark_speed, B=update_cost, C=time_opc)
    else:
        jobs = dict(A=lambda d, s: task_a(d, s, a.force), B=task_b, C=task_c)
    for t in a.task:
        t0 = time.time()
        jobs[t](ds, SP)
        print(f"== Task {t} finished in {time.time() - t0:.0f} s", flush=True)
