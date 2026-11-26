"""Stage: evaluation - metrics and the surrogate-vs-simulator comparison shared by the scripts, notebook and demo."""
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from . import config as C
from . import data_gen as data, simulator as sim


# ==============================================================================================
# Metrics: accuracy, process window, classification, timing
# ==============================================================================================
def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)))


def iou(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def abs_stats(x, prefix=""):
    """mean / P95 / max of |x| (nm)."""
    x = np.abs(np.asarray(x, np.float64))
    if x.size == 0:
        return {f"{prefix}mean": float("nan"), f"{prefix}p95": float("nan"), f"{prefix}max": float("nan")}
    return {f"{prefix}mean": float(x.mean()), f"{prefix}p95": float(np.percentile(x, 95)), f"{prefix}max": float(x.max())}


def classification(y, score, fa_rates=(0.05, 0.10), recall_targets=(0.90, 0.95, 0.99)):
    """Hotspot metrics. Escape rate = 1 - recall; false-alarm rate = FP / negatives."""
    y = np.asarray(y, bool)
    score = np.asarray(score, np.float64)
    out = dict(n=int(len(y)), positives=int(y.sum()), pr_auc=float(average_precision_score(y, score)),
               roc_auc=float(roc_auc_score(y, score)))
    fpr, tpr, _ = roc_curve(y, score)
    for fa in fa_rates:
        out[f"recall_at_fa{int(fa * 100)}"] = float(np.interp(fa, fpr, tpr))
    for r in recall_targets:
        k = int(np.searchsorted(tpr, r))
        out[f"fa_at_recall{int(r * 100)}"] = float(fpr[min(k, len(fpr) - 1)])
    return out


def binary_decision(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fp = int((y & pred).sum()), int((~y & pred).sum())
    fn, tn = int((y & ~pred).sum()), int((~y & ~pred).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, recall=tp / max(tp + fn, 1), precision=tp / max(tp + fp, 1),
                escape_rate=fn / max(tp + fn, 1), false_alarm_rate=fp / max(fp + tn, 1),
                accuracy=(tp + tn) / max(len(y), 1))


def pr_curve(y, score):
    p, r, _ = precision_recall_curve(np.asarray(y, bool), np.asarray(score, np.float64))
    return p, r


def bossung(line_nm, pitch_nm, focus, doses, threshold=None):
    """Printed CD (nm) of a periodic grating: dict dose -> array over focus."""
    return {d: np.array([sim.grating_cd(line_nm, pitch_nm, z, d, threshold) for z in focus]) for d in doses}


def depth_of_focus(focus, cd, target, tol=0.10):
    """Largest symmetric focus range (nm, full width) around best focus with |CD - target| <= tol * target.

    focus must be sorted and include 0; the model is symmetric so we scan |z|.
    """
    focus, cd = np.asarray(focus, float), np.asarray(cd, float)
    ok = np.abs(cd - target) <= tol * target
    best = 0.0
    for z, good in sorted(zip(np.abs(focus), ok)):
        if not good:
            break
        best = z
    return 2 * best


def timed(fn, *args, repeats=5, warmup=1, **kw):
    """Median wall-clock seconds of fn(*args) after warm-up."""
    for _ in range(warmup):
        fn(*args, **kw)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args, **kw)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


# ==============================================================================================
# Surrogate vs. simulator: printed contours, edge placement and topology on held-out clips
# ==============================================================================================
KINDS = ("side", "line-end", "corner")


def sites_for(ds, idx):
    return [data.edge_samples(ds.masks[i]) for i in idx]


def latent256(aerial32):
    return sim.resist_latent(torch.as_tensor(np.asarray(aerial32), dtype=torch.float32), 256).numpy()


def prob256(logits64):
    """End-to-end resist model output -> printed probability on the 4 nm grid (bilinear, area-consistent)."""
    p = torch.sigmoid(torch.as_tensor(np.asarray(logits64), dtype=torch.float32))[:, None]
    return torch.nn.functional.interpolate(p, scale_factor=4, mode="bilinear", align_corners=False)[:, 0].numpy()


def compare(pred_fn, ds, idx, focus_idx, sites, ref_cache=None, doses=(1.0,), chunk=100, logits=False):
    """Surrogate vs. simulator on clips `idx` at focus levels `focus_idx` and doses.

    pred_fn(clip_indices, focus_nm) -> (n, 32, 32) aerial images, or for an end-to-end resist model
    (logits=True) pred_fn(clip_indices, focus_nm, dose) -> (n, 64, 64) printed logits.
    ref_cache: dict reused across models so the simulator's EPE is computed once.
    Returns one record per (clip, focus, dose): rmse, iou, dEPE per site (nm), site kind.
    """
    th = sim.anchored_threshold()
    ref_cache = {} if ref_cache is None else ref_cache
    recs = []
    for fi in focus_idx:
        z = ds.focus_levels[fi]
        for s0 in range(0, len(idx), chunk):
            ii, ss = idx[s0:s0 + chunk], sites[s0:s0 + chunk]
            ref_aer = ds.aerial[ii, fi]
            ref_lat = latent256(ref_aer)
            if not logits:
                pa = pred_fn(ii, z)
                p_lat = latent256(pa)
                rm = np.sqrt(((pa - ref_aer) ** 2).mean(axis=(-2, -1)))
            for d in doses:
                if logits:
                    p_lat, p_dose, p_th, rm = prob256(pred_fn(ii, z, d)), 1.0, 0.5, np.full(len(ii), np.nan)
                else:
                    p_dose, p_th = d, th
                for j, i in enumerate(ii):
                    key = (int(i), fi, d)
                    if key not in ref_cache:
                        ref_cache[key] = data.epe(ref_lat[j], ss[j], d, th)
                    pe = data.epe(p_lat[j], ss[j], p_dose, p_th)
                    pp, rp = p_dose * p_lat[j] > p_th, d * ref_lat[j] > th
                    union = (pp | rp).sum()
                    recs.append(dict(clip=int(i), focus=z, dose=d, rmse=float(rm[j]),
                                     iou=float((pp & rp).sum() / union) if union else 1.0,
                                     depe=pe - ref_cache[key], kind=ss[j]["kind"]))
    return recs


def summarize(recs, ds):
    """Aggregate records: overall, by focus, by dose, by family, by edge kind (corner sites excluded)."""
    def agg(rs):
        d = np.concatenate([r["depe"][r["kind"] != 2] for r in rs]) if rs else np.zeros(0)
        a = np.abs(d)
        rm = [r["rmse"] for r in rs if np.isfinite(r["rmse"])]
        return dict(n=len(rs), rmse=float(np.mean(rm)) if rm else float("nan"),
                    iou=float(np.mean([r["iou"] for r in rs])),
                    depe_mean=float(a.mean()) if a.size else float("nan"),
                    depe_p95=float(np.percentile(a, 95)) if a.size else float("nan"),
                    depe_p99=float(np.percentile(a, 99)) if a.size else float("nan"),
                    depe_max=float(a.max()) if a.size else float("nan"),
                    within_1nm=float((a <= 1).mean()) if a.size else float("nan"),
                    within_2nm=float((a <= 2).mean()) if a.size else float("nan"))
    out = dict(overall=agg(recs))
    out["by_focus"] = {f"{z:g}": agg([r for r in recs if r["focus"] == z]) for z in sorted({r["focus"] for r in recs})}
    out["by_dose"] = {f"{d:g}": agg([r for r in recs if r["dose"] == d]) for d in sorted({r["dose"] for r in recs})}
    out["by_family"] = {C.FAMILIES[f]: agg([r for r in recs if ds.family[r["clip"]] == f])
                        for f in sorted({int(ds.family[r["clip"]]) for r in recs})}
    kinds = {}
    for k, name in enumerate(KINDS):
        a = np.abs(np.concatenate([r["depe"][r["kind"] == k] for r in recs])) if recs else np.zeros(0)
        kinds[name] = dict(n_sites=int(a.size), depe_mean=float(a.mean()) if a.size else float("nan"),
                           depe_p95=float(np.percentile(a, 95)) if a.size else float("nan"))
    out["by_kind"] = kinds
    return out


def per_clip_max(recs):
    """Worst |dEPE| (non-corner) per (clip, focus, dose) record - drives the failure gallery."""
    return np.array([np.abs(r["depe"][r["kind"] != 2]).max() if (r["kind"] != 2).any() else 0.0 for r in recs])
