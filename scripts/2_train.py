"""Stage 2 - train every model (CRISP-DM modeling).

  surrogates  the forward-surrogate runs: U-Net / FNO / CNN / Gaussian, ablations, seeds, splits
  hotspot     DRC-rule and logistic hotspot baselines (fit on the training split) and the hotspot CNNs (S1, S2)
  opcnet      process-window ILT masks of 500 training clips -> supervised one-shot OPC network

Every run is skipped when its checkpoint exists (use --force to retrain). CPU training is overhead-bound, so
two or three terminals with different --only lists train faster than one terminal with many threads.

Usage:  python scripts/2_train.py                        # everything that is not trained yet
        python scripts/2_train.py --list                 # the run table
        python scripts/2_train.py --only fno_film_S1 hotspot
Output: results/2_train/: checkpoints/<name>.pt, train_<name>.json, hotspot_baselines.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from litho import config as C, data_gen as data, evaluation as evaluate, mask_correction as opc, models  # noqa: E402

UNET, FNO = dict(arch="unet"), dict(arch="fno", lr=1e-3)
SURROGATES = {   # run name -> settings that differ from models.DEFAULTS
    "unet_film_S1": UNET, "fno_film_S1": FNO,
    "unet_film_S2": {**UNET, "split": "S2"}, "fno_film_S2": {**FNO, "split": "S2"},
    "unet_film_S2c": {**UNET, "split": "S2c"}, "fno_film_S2c": {**FNO, "split": "S2c"},
    "unet_film_S3": {**UNET, "split": "S3"}, "fno_film_S3": {**FNO, "split": "S3"},
    "cnn_S1": dict(arch="cnn"),
    "gauss_S1": dict(arch="gauss", steps=400, lr=0.05),
    "unet_nocond_S1": {**UNET, "cond": "none"}, "fno_nocond_S1": {**FNO, "cond": "none"},
    "unet_channel_S1": {**UNET, "cond": "channel"},
    "unet_nobl_S1": {**UNET, "band_limit": False}, "fno_nobl_S1": {**FNO, "band_limit": False},
    "unet_contour_S1": {**UNET, "loss": "contour"},
    "unet_resist_S1": {**UNET, "target": "resist"}, "fno_resist_S1": {**FNO, "target": "resist"},
    "unet_film_S1_seed1": {**UNET, "seed": 1}, "unet_film_S1_seed2": {**UNET, "seed": 2},
    "fno_film_S1_seed1": {**FNO, "seed": 1}, "fno_film_S1_seed2": {**FNO, "seed": 2},
    "unet_film_S1_f10": {**UNET, "fraction": 0.10}, "unet_film_S1_f25": {**UNET, "fraction": 0.25},
    "unet_film_S1_f50": {**UNET, "fraction": 0.50},
}
OTHER = ("hotspot", "opcnet")


def surrogate_cfg(name, steps=None):
    cfg = {**dict(split="S1"), **SURROGATES[name]}
    cfg["focus_max"] = C.S3_TRAIN_FOCUS_MAX if cfg["split"] == "S3" else C.FOCUS_MAX
    if steps:
        cfg["steps"] = steps
    return cfg


def train_surrogate_run(ds, splits, name, steps=None):
    cfg = surrogate_cfg(name, steps)
    sp = splits["S1" if cfg["split"] == "S3" else cfg["split"]]       # S3 = S1 clips, training focus <= 45 nm
    print(f"[{name}] {cfg}", flush=True)
    model, cfg, info = models.train_surrogate(cfg, ds, sp["train"], sp["val"], log=print)
    models.save(model, cfg, info, name)
    (C.TRAIN_DIR / f"train_{name}.json").write_text(json.dumps(dict(cfg=cfg, **info), indent=2))
    print(f"[{name}] done: best val {info['best_val']:.3e}, {info['params']} params, {info['seconds']:.0f} s", flush=True)


def train_hotspot_detectors(ds, splits, steps=None):
    """Task B detectors that need fitting. The surrogate + rule detector reuses the Task A surrogates."""
    steps = steps or 1500
    F = data.cached_features(ds)
    out = {}
    for split in ("S1", "S2"):
        sp = splits[split]
        tr, te, y = sp["train"], sp["test"], ds.hotspot
        rule = data.DRCRule().fit(F[tr], y[tr])
        logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        logit.fit(data.model_inputs(F[tr]), y[tr])
        coef = dict(zip(data.FEATURES, logit[-1].coef_[0].round(3).tolist()))
        out[split] = dict(
            drc_rule=dict(limits=dict(min_width_nm=rule.w, min_space_nm=rule.s, min_area_nm2=rule.a),
                          **evaluate.classification(y[te], rule.score(F[te])),
                          decision=evaluate.binary_decision(y[te], rule.score(F[te]) >= 1)),
            logistic=dict(coefficients=coef, **evaluate.classification(
                y[te], logit.predict_proba(data.model_inputs(F[te]))[:, 1])),
        )
        print(f"[{split}] DRC rule {out[split]['drc_rule']['limits']} PR-AUC {out[split]['drc_rule']['pr_auc']:.3f} | "
              f"logistic PR-AUC {out[split]['logistic']['pr_auc']:.3f}", flush=True)
        print(f"[{split}] training hotspot CNN", flush=True)
        model, info = models.train_hotspot(ds, tr, sp["val"], steps=steps)
        models.save(model, dict(arch="hotspot", split=split, steps=steps), info, f"hotspot_cnn_{split}")
        out[split]["cnn_train"] = {k: v for k, v in info.items() if k != "history"}
    (C.TRAIN_DIR / "hotspot_baselines.json").write_text(json.dumps(out, indent=2))


def train_opcnet(ds, splits, steps=None, iters=150):
    """Learned OPC: PW-aware ILT labels on 100 training clips per family, then supervised OPCNet training."""
    sp = splits["S1"]
    tr = data.pick_per_family(sp["train"], ds.family, 100, 2)
    va = data.pick_per_family(sp["val"], ds.family, 8, 3)
    lm = opc.LithoModel()
    print(f"Generating ILT labels for {len(tr)} training + {len(va)} validation clips ...", flush=True)
    t0 = time.time()
    y_tr = opc.batched_ilt(ds.masks[tr].astype(np.float32), lm, 25, iters=iters, conditions=opc.PW_CONDITIONS)
    y_va = opc.batched_ilt(ds.masks[va].astype(np.float32), lm, 25, iters=iters, conditions=opc.PW_CONDITIONS)
    label_seconds = time.time() - t0
    net, info = opc.train_opcnet(ds.masks[tr], y_tr, ds.masks[va], y_va, steps=steps or 800)
    info["label_seconds"] = label_seconds
    info["n_train"], info["n_val"] = int(len(tr)), int(len(va))
    models.save(net, dict(arch="opcnet"), {k: float(v) if isinstance(v, (int, float)) else v for k, v in info.items()},
                "opcnet")


def done(name):
    files = ("hotspot_cnn_S1", "hotspot_cnn_S2") if name == "hotspot" else (name,)
    return all((C.CKPT_DIR / f"{f}.pt").exists() for f in files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(SURROGATES) + list(OTHER), metavar="RUN",
                    help="train only these runs (see --list)")
    ap.add_argument("--force", action="store_true", help="retrain even if the checkpoint exists")
    ap.add_argument("--steps", type=int, help="override the number of training steps (quick tests)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--list", action="store_true", help="print the run table and exit")
    a = ap.parse_args()
    if a.list:
        for name in SURROGATES:
            print(f"  {name:20s} {'trained' if done(name) else 'todo   '}  {surrogate_cfg(name)}")
        for name in OTHER:
            print(f"  {name:20s} {'trained' if done(name) else 'todo   '}")
        raise SystemExit
    torch.set_num_threads(a.threads)
    C.ensure_dirs()
    todo = [n for n in (a.only or list(SURROGATES) + list(OTHER)) if a.force or not done(n)]
    print(f"{len(todo)} run(s) to train: {', '.join(todo) or '-'}", flush=True)
    if not todo:
        raise SystemExit
    ds = data.Dataset()
    splits = data.splits(ds)
    for name in todo:
        t0 = time.time()
        if name == "hotspot":
            train_hotspot_detectors(ds, splits, a.steps)
        elif name == "opcnet":
            train_opcnet(ds, splits, a.steps)
        else:
            train_surrogate_run(ds, splits, name, a.steps)
        print(f"== {name} finished in {time.time() - t0:.0f} s", flush=True)
