"""Stage: prepare the input - layout generator, printed-pattern labels, layout features, dataset and splits.

Layouts: rule-based Manhattan clips in five families on the 8 nm, 128 x 128 mask grid. Every feature stays
MARGIN_PX (96 nm) inside the clip, so neighbouring tiles of the periodic layout are >= 192 nm apart and no
polygon crosses the clip boundary (keeps connectivity labels unambiguous). Families define the
out-of-distribution split (S2): F1, F2, F4 train; F3, F5 never seen.
Labels: topological defects (hotspots) and edge placement error (EPE) of a printed pattern.
Features: geometric layout features for the DRC-style and logistic-regression hotspot baselines.
"""
import hashlib
import json
import platform
import time

import numpy as np
import torch
from scipy import ndimage

from . import config as C
from . import simulator as sim

# ==============================================================================================
# Layout generator
# ==============================================================================================
N, M = C.N, C.MARGIN_PX
LO, HI = M, C.N - M                      # design window [LO, HI) in pixels
WIN = HI - LO                            # 104 px = 832 nm


class Placer:
    """Places bitmaps inside the design window while enforcing a minimum spacing (keep-out map)."""

    def __init__(self, min_space):
        self.mask = np.zeros((N, N), np.uint8)
        self.keep_out = np.zeros((N, N), bool)
        self.s = int(min_space)

    def try_place(self, shape, y, x):
        h, w = shape.shape
        if y < LO or x < LO or y + h > HI or x + w > HI:
            return False
        if (self.keep_out[y:y + h, x:x + w] & shape.astype(bool)).any():
            return False
        self.mask[y:y + h, x:x + w] |= shape
        grown = np.zeros((N, N), bool)
        grown[y:y + h, x:x + w] = shape.astype(bool)
        self.keep_out |= ndimage.binary_dilation(grown, np.ones((2 * self.s + 1, 2 * self.s + 1), bool))
        return True

    def place_random(self, rng, shape, tries=60):
        h, w = shape.shape
        if h > WIN or w > WIN:
            return False
        for _ in range(tries):
            y, x = rng.integers(LO, HI - h + 1), rng.integers(LO, HI - w + 1)
            if self.try_place(shape, int(y), int(x)):
                return True
        return False


def _d4(rng, m):
    """Random rotation by a multiple of 90 degrees and optional mirror (the optics are D4-symmetric)."""
    m = np.rot90(m, int(rng.integers(4)))
    return np.ascontiguousarray(m[:, ::-1] if rng.random() < 0.5 else m)


# F1 - gratings: line/space arrays, iso to dense, optional odd-width line
def gen_grating(rng):
    w, s = int(rng.integers(5, 13)), int(rng.integers(5, 21))          # 40-96 nm lines, 40-160 nm spaces
    n_max = (WIN + s) // (w + s)
    n_lines = int(rng.integers(1, min(n_max, 9) + 1))
    widths = [w] * n_lines
    if n_lines > 2 and rng.random() < 0.3:                             # one line of a different width
        widths[int(rng.integers(n_lines))] = int(rng.integers(5, 13))
    span = sum(widths) + s * (n_lines - 1)
    if span > WIN:
        return gen_grating(rng)
    length = int(rng.integers(40, WIN + 1))
    m = np.zeros((N, N), np.uint8)
    x0 = LO + int(rng.integers(0, WIN - length + 1))
    y = LO + int(rng.integers(0, WIN - span + 1))
    for wk in widths:
        m[y:y + wk, x0:x0 + length] = 1
        y += wk + s
    return _d4(rng, m), dict(width_nm=w * C.DX, space_nm=s * C.DX, n_lines=n_lines, length_nm=length * C.DX)


# F2 - line ends: tip-to-tip gaps in a line array and tip-to-line configurations
def gen_line_ends(rng):
    w, s = int(rng.integers(5, 11)), int(rng.integers(6, 17))          # 40-80 nm lines, 48-128 nm spaces
    n_lines = int(rng.integers(2, min((WIN + s) // (w + s), 6) + 1))
    gap = int(rng.integers(5, 16))                                      # 40-120 nm tip-to-tip
    aligned = rng.random() < 0.5
    tip_to_line = rng.random() < 0.35
    m = np.zeros((N, N), np.uint8)
    x_end = HI - (w + gap if tip_to_line else 0)
    span = n_lines * w + (n_lines - 1) * s
    y = LO + int(rng.integers(0, WIN - span + 1))
    cut0 = int(rng.integers(LO + 16, x_end - 16 - gap))
    for _ in range(n_lines):
        m[y:y + w, LO:x_end] = 1
        if rng.random() < 0.8:
            c = cut0 if aligned else int(rng.integers(LO + 12, x_end - 12 - gap))
            m[y:y + w, c:c + gap] = 0
        y += w + s
    if tip_to_line:                                                     # perpendicular line facing the tips
        m[LO:HI, HI - w:HI] = 1
    return _d4(rng, m), dict(width_nm=w * C.DX, space_nm=s * C.DX, gap_nm=gap * C.DX, n_lines=n_lines,
                             aligned=bool(aligned), tip_to_line=bool(tip_to_line))


# F3 - contacts / vias: dense, staggered, random and isolated holes
def gen_contacts(rng):
    a = int(rng.integers(8, 15))                                        # 64-112 nm holes
    b = a if rng.random() < 0.7 else int(rng.integers(a, a + 7))        # some rectangular (bar) vias
    s = int(rng.integers(5, 17))                                        # 40-128 nm spaces
    mode = rng.choice(["array", "staggered", "random", "isolated"])
    m = np.zeros((N, N), np.uint8)
    if mode in ("array", "staggered"):
        py, px = a + s, b + s
        ny = int(rng.integers(1, min((WIN + s) // py, 7) + 1))
        nx = int(rng.integers(2, min((WIN + s - (px // 2 if mode == "staggered" else 0)) // px, 7) + 1))
        y0 = LO + int(rng.integers(0, WIN - (ny * py - s) + 1))
        x_room = WIN - (nx * px - s) - (px // 2 if mode == "staggered" else 0)
        x0 = LO + int(rng.integers(0, max(x_room, 0) + 1))
        for i in range(ny):
            off = px // 2 if (mode == "staggered" and i % 2) else 0
            for j in range(nx):
                y, x = y0 + i * py, x0 + off + j * px
                m[y:y + a, x:x + b] = 1
    else:
        pl = Placer(s if mode == "random" else max(s, 20))
        n = int(rng.integers(4, 16)) if mode == "random" else int(rng.integers(1, 4))
        for _ in range(n):
            pl.place_random(rng, np.ones((a, b), np.uint8))
        m = pl.mask
    if m.sum() == 0:
        return gen_contacts(rng)
    return _d4(rng, m), dict(size_nm=a * C.DX, size2_nm=b * C.DX, space_nm=s * C.DX, mode=str(mode))


# F4 - bends: L, T, U, jog and comb shapes
def _shape(rng, kind, w):
    a, b = int(rng.integers(3 * w, 7 * w)), int(rng.integers(3 * w, 7 * w))
    a, b = min(a, WIN - 2), min(b, WIN - 2)
    if kind == "L":
        s = np.zeros((b, a), np.uint8); s[-w:, :] = 1; s[:, :w] = 1
    elif kind == "T":
        s = np.zeros((b, a), np.uint8); s[:w, :] = 1; c = (a - w) // 2; s[:, c:c + w] = 1
    elif kind == "U":
        g = int(rng.integers(5, 13))                                    # inner space 40-96 nm
        a = 2 * w + g
        s = np.zeros((b, a), np.uint8); s[:, :w] = 1; s[:, -w:] = 1; s[-w:, :] = 1
    elif kind == "jog":
        off = int(rng.integers(w + 4, 3 * w + 1))
        s = np.zeros((off + w, 2 * a), np.uint8)
        s[:w, :a] = 1; s[:off + w, a - w:a] = 1; s[off:off + w, a - w:] = 1
        s = s[:, :min(2 * a, WIN - 2)]
    else:                                                               # comb: spine + teeth
        g = int(rng.integers(5, 13))
        n_teeth = int(rng.integers(2, 5))
        width = n_teeth * w + (n_teeth - 1) * g
        s = np.zeros((b, width), np.uint8); s[-w:, :] = 1
        for k in range(n_teeth):
            s[:, k * (w + g):k * (w + g) + w] = 1
    return s


def gen_bends(rng):
    w = int(rng.integers(5, 10))                                        # 40-72 nm wires
    sp = int(rng.integers(5, 11))                                       # 40-80 nm between shapes
    pl = Placer(sp)
    kinds = []
    for _ in range(int(rng.integers(1, 5))):
        kind = str(rng.choice(["L", "T", "U", "jog", "comb"]))
        shp = np.rot90(_shape(rng, kind, w), int(rng.integers(4)))
        if pl.place_random(rng, np.ascontiguousarray(shp)):
            kinds.append(kind)
    if not kinds:
        return gen_bends(rng)
    return _d4(rng, pl.mask), dict(width_nm=w * C.DX, space_nm=sp * C.DX, shapes=kinds)


# F5 - random Manhattan rectangles with min-width / min-space rules (rejection sampling)
def gen_random(rng):
    min_w, min_s = int(rng.integers(7, 10)), int(rng.integers(6, 10))  # 56-72 nm width, 48-72 nm space
    n_rects = int(rng.integers(5, 12))
    pl = Placer(min_s)
    placed = 0
    for _ in range(200):
        h, w = (int(v) for v in rng.integers(min_w, 40, size=2))
        if pl.place_random(rng, np.ones((h, w), np.uint8), tries=1):
            placed += 1
            if placed == n_rects:
                break
    if placed == 0:
        return gen_random(rng)
    return pl.mask, dict(min_width_nm=min_w * C.DX, min_space_nm=min_s * C.DX, n_rects=placed)


GENERATORS = (gen_grating, gen_line_ends, gen_contacts, gen_bends, gen_random)


def generate(family, seed):
    """Deterministic clip: (mask uint8 (128, 128), params) for family index 0..4 and an integer seed."""
    mask, params = GENERATORS[family](np.random.default_rng(seed))
    return mask.astype(np.uint8), params


def demo_layout():
    """Hand-drawn 1 um clip used for Figure 1: 48 nm dense lines (112 nm pitch) with a 48 nm tip-to-tip
    gap, a 48 nm isolated line and an L-shape. It prints at nominal but the isolated line vanishes at
    the (dose 0.95, focus 60 nm) process-window corner."""
    m = np.zeros((N, N), np.uint8)
    for k, y in enumerate((56, 70, 84)):
        if k == 1:
            m[y:y + 6, 12:61] = 1; m[y:y + 6, 67:116] = 1
        else:
            m[y:y + 6, 12:116] = 1
    m[12:44, 24:30] = 1                                                 # isolated line
    m[20:26, 52:108] = 1; m[20:44, 102:108] = 1                         # L-shape
    return m


# ==============================================================================================
# Labels: topological defects (hotspot rule) and edge placement error
# ==============================================================================================
DEFECTS = ("bridge", "break", "missing", "extra")


def defects(target, printed_mask, min_px=2):
    """Compare printed vs. target topology on the 8 nm grid. Returns bool[4] in DEFECTS order.

    bridge  - one printed component touches >= 2 target polygons (short circuit)
    break   - one target polygon is covered by >= 2 printed components (open / pinch-off)
    missing - a target polygon has < 20 % of its area printed (vanished line or via)
    extra   - a printed component of >= 4 px touches no target polygon (side-lobe printing)
    """
    t_lab, nt = ndimage.label(target)
    p_lab, npc = ndimage.label(printed_mask)
    both = (t_lab > 0) & (p_lab > 0)
    ov = np.bincount(t_lab[both] * (npc + 1) + p_lab[both], minlength=(nt + 1) * (npc + 1))
    ov = ov.reshape(nt + 1, npc + 1)[1:, 1:]
    sig = ov >= min_px
    t_area = np.bincount(t_lab.ravel(), minlength=nt + 1)[1:]
    p_area = np.bincount(p_lab.ravel(), minlength=npc + 1)[1:]
    return np.array([
        bool((sig.sum(0) >= 2).any()),
        bool((sig.sum(1) >= 2).any()),
        bool((ov.sum(1) < 0.2 * t_area).any()),
        bool(((ov.sum(0) == 0) & (p_area >= 4)).any()),
    ])


def pw_defects(target, aerial_by_focus, threshold=None, doses=C.PW_DOSES):
    """Defect flags at every process-window corner: (n_focus, n_dose, 4) bool.

    aerial_by_focus: (n_focus, n, n) aerial images (any band-limited grid) at the PW focus values.
    """
    threshold = sim.anchored_threshold() if threshold is None else threshold
    lat = sim.resist_latent(torch.as_tensor(np.asarray(aerial_by_focus, np.float32)), C.N).numpy()
    return np.stack([np.stack([defects(target, d * l > threshold) for d in doses]) for l in lat])


def _runs(e):
    """For a bool map e with runs along axis 0: run start and end index of every pixel."""
    n = e.shape[0]
    idx = np.arange(n)[:, None]
    pad = np.zeros((1, e.shape[1]), bool)
    first = e & ~np.vstack([pad, e[:-1]])
    last = e & ~np.vstack([e[1:], pad])
    start = np.maximum.accumulate(np.where(first, idx, -1), axis=0)
    end = np.minimum.accumulate(np.where(last, idx, 2 * n)[::-1], axis=0)[::-1]
    return start, end


def edge_samples(target, step=2, corner_px=2, line_end_px=15):
    """EPE sample sites on the edges of a Manhattan target.

    Sites are pixel-edge midpoints every `step` pixels (16 nm). Returns a dict of arrays:
    y, x - position in mask-pixel coordinates (pixel j centred at j); ny, nx - outward unit normal;
    kind - 0 side, 1 line-end (edge run <= 120 nm), 2 corner (within 16 nm of a corner).
    """
    t = np.asarray(target, np.int8)
    out = {k: [] for k in ("y", "x", "ny", "nx", "kind")}

    def collect(d, axis):
        # d = t[k+1] - t[k] along `axis`; +1 -> feature after the edge (normal points backwards)
        for sign in (1, -1):
            e = d == sign
            ee = e if axis == 1 else e.T          # runs must lie along axis 0 of `ee`
            start, end = _runs(ee)
            r, c = np.nonzero(ee)
            s, en = start[r, c], end[r, c]
            keep = (r - s) % step == 0
            r, c, s, en = r[keep], c[keep], s[keep], en[keep]
            length = en - s + 1
            dist = np.minimum(r - s, en - r)
            kind = np.where(dist < corner_px, 2, np.where(length <= line_end_px, 1, 0))
            if axis == 1:                          # vertical edge between columns c and c+1
                y, x, ny, nx = r, c + 0.5, 0 * r, -sign + 0 * r
            else:                                  # horizontal edge between rows c and c+1 (ee = e.T)
                y, x, ny, nx = c + 0.5, r, -sign + 0 * r, 0 * r
            for k, v in zip(("y", "x", "ny", "nx", "kind"), (y, x, ny, nx, kind)):
                out[k].append(np.asarray(v, np.float32))

    collect(t[:, 1:] - t[:, :-1], axis=1)
    collect(t[1:, :] - t[:-1, :], axis=0)
    return {k: np.concatenate(v) for k, v in out.items()}


def epe(latent256, samples, dose=1.0, threshold=None, search_nm=40.0, step_nm=1.0):
    """Signed EPE (nm) at each sample: distance along the outward normal from the target edge to the
    printed contour dose * latent = threshold (positive = printed outside the target).

    latent256: Gaussian-diffused aerial image on the 4 nm (256 x 256) grid; index q <-> pixel q / 2.
    Sites with no contour within +/- search_nm saturate at +/- search_nm.
    """
    threshold = sim.anchored_threshold() if threshold is None else threshold
    t = np.arange(-search_nm, search_nm + step_nm / 2, step_nm)
    r = latent256.shape[-1] / C.N
    qy = r * (samples["y"][:, None] + samples["ny"][:, None] * t[None] / C.DX)
    qx = r * (samples["x"][:, None] + samples["nx"][:, None] * t[None] / C.DX)
    f = dose * ndimage.map_coordinates(latent256, [qy.ravel(), qx.ravel()], order=3, mode="grid-wrap")
    f = f.reshape(qy.shape) - threshold
    pos = f > 0
    change = pos[:, 1:] != pos[:, :-1]
    tm = 0.5 * (t[1:] + t[:-1])
    dist = np.where(change, np.abs(tm)[None], np.inf)
    j = dist.argmin(1)
    rows = np.arange(len(j))
    has = np.isfinite(dist[rows, j])
    f0, f1 = f[rows, j], f[rows, j + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        tc = t[j] + step_nm * f0 / (f0 - f1)
    centre = len(t) // 2
    return np.where(has, tc, np.where(pos[:, centre], search_nm, -search_nm)).astype(np.float32)


# ==============================================================================================
# Layout features (DRC-style rule and logistic-regression hotspot baselines)
# ==============================================================================================
FEATURES = ("min_width_nm", "min_space_nm", "min_area_nm2", "density", "n_polygons", "n_line_ends",
            "perimeter_um", "n_corners")


def _run_lengths(b):
    """Length of the horizontal and vertical run through every True pixel; runs touching the border -> inf."""
    out = []
    for arr in (b, b.T):
        lab, n = ndimage.label(arr, structure=[[0, 0, 0], [1, 1, 1], [0, 0, 0]])
        size = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
        border = np.unique(np.concatenate([lab[:, 0], lab[:, -1]]))
        size[border] = np.inf
        size[0] = np.inf
        out.append(size[lab])
    return out[0], out[1].T


def layout_features(mask):
    m = np.asarray(mask, bool)
    h, v = _run_lengths(m)
    min_w = np.min(np.minimum(h, v)[m]) if m.any() else np.inf
    hs, vs = _run_lengths(~m)
    space = np.minimum(hs, vs)[~m]
    min_s = space.min() if np.isfinite(space).any() else np.inf
    lab, n = ndimage.label(m)
    area = np.bincount(lab.ravel())[1:]
    perim = np.abs(np.diff(m.astype(np.int8), axis=0)).sum() + np.abs(np.diff(m.astype(np.int8), axis=1)).sum()
    # line ends: edge runs of <= 120 nm; corners: 2x2 windows with an odd number of filled pixels
    win = m[:-1, :-1].astype(int) + m[1:, :-1] + m[:-1, 1:] + m[1:, 1:]
    corners = int(((win == 1) | (win == 3)).sum())
    short = 0
    for d in (np.diff(m.astype(np.int8), axis=0), np.diff(m.astype(np.int8), axis=1).T):
        for s in (1, -1):
            e = d == s
            lab_e, ne = ndimage.label(e, structure=[[0, 0, 0], [1, 1, 1], [0, 0, 0]])
            if ne:
                short += int((np.bincount(lab_e.ravel())[1:] <= 15).sum())
    cap = C.N * C.DX
    return np.array([min(min_w * C.DX, cap), min(min_s * C.DX, cap), area.min() * C.DX ** 2 if n else 0.0,
                     m.mean(), n, short, perim * C.DX / 1000, corners], np.float64)


def feature_matrix(masks):
    return np.stack([layout_features(m) for m in masks])


def model_inputs(F):
    """Log-transform size features for the logistic model."""
    X = F.copy()
    X[:, :3] = np.log(X[:, :3] + 1.0)
    return X


class DRCRule:
    """Engineering reference: litho-aware design rule check (min width, min space, min polygon area).

    score = max(W*/min_width, S*/min_space, A*/min_area); hotspot if score >= 1. The three limits are
    calibrated on the training split by grid search (max F1), like tuning a DRC deck to litho data.
    """

    def __init__(self, w=48.0, s=48.0, a=64.0 ** 2):
        self.w, self.s, self.a = w, s, a

    def score(self, F):
        return np.max(np.stack([self.w / F[:, 0], self.s / F[:, 1], self.a / np.maximum(F[:, 2], 1.0)]), axis=0)

    def fit(self, F, y):
        y = np.asarray(y, bool)
        best = (-1.0, None)
        for w in np.arange(40, 81, 8):
            for s in np.arange(40, 105, 8):
                for a in np.arange(40, 105, 8) ** 2:
                    p = np.max(np.stack([w / F[:, 0], s / F[:, 1], a / np.maximum(F[:, 2], 1.0)]), axis=0) >= 1
                    tp = (p & y).sum()
                    f1 = 2 * tp / max(p.sum() + y.sum(), 1)
                    if f1 > best[0]:
                        best = (f1, (float(w), float(s), float(a)))
        self.w, self.s, self.a = best[1]
        return self


# ==============================================================================================
# Dataset: generation, storage, loading and the S1 / S2 / S3 splits
# ==============================================================================================
def clip_seed(family, i):
    return C.SEED * 1_000_000 + family * 100_000 + i


def generate_masks(n_per_family, log=print):
    """Unique masks for every family (exact duplicates are rejected to prevent split leakage)."""
    masks, fam, seeds, params, seen = [], [], [], [], set()
    for f in range(len(C.FAMILIES)):
        i = k = 0
        while k < n_per_family:
            seed = clip_seed(f, i)
            i += 1
            m, p = generate(f, seed)
            h = hashlib.sha1(np.packbits(m).tobytes()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            masks.append(m); fam.append(f); seeds.append(seed); params.append(json.dumps(p)); k += 1
        log(f"  {C.FAMILIES[f]}: {n_per_family} clips ({i - n_per_family} duplicates rejected)")
    return np.stack(masks), np.array(fam, np.int8), np.array(seeds, np.int64), np.array(params)


def simulate(masks, focus_levels=C.FOCUS_LEVELS, batch=128, sim_=None):
    """Aerial images on the 32 x 32 band-limited grid for every focus level: (n, n_focus, 32, 32) float32."""
    sim_ = sim_ or sim.Simulator(n_out=32)
    out = np.zeros((len(masks), len(focus_levels), 32, 32), np.float32)
    with torch.no_grad():
        for i in range(0, len(masks), batch):
            x = torch.tensor(masks[i:i + batch], dtype=torch.float32)
            for j, z in enumerate(focus_levels):
                out[i:i + batch, j] = sim_.aerial(x, z).numpy()
    return out


def hotspot_labels(masks, aerial, focus_levels=C.FOCUS_LEVELS):
    """Defect flags at the process-window corners: (n, n_pw_focus, n_pw_dose, 4) bool."""
    idx = [focus_levels.index(z) for z in C.PW_FOCUS]
    th = sim.anchored_threshold()
    return np.stack([pw_defects(m, a[idx], th) for m, a in zip(masks, aerial)])


def aerial_path(path, z):
    """Aerial images at focus z are stored apart from the rest so every file stays under GitHub's 100 MB limit."""
    return path.with_name(f"{path.stem}_{z:g}nm.npz")


def build_dataset(n_per_family=2000, path=C.DATASET_PATH, log=print):
    C.ensure_dirs()
    t0 = time.time()
    log(f"Generating {n_per_family} clips x {len(C.FAMILIES)} families")
    masks, fam, seeds, params = generate_masks(n_per_family, log)
    t1 = time.time()
    log(f"Simulating {len(masks)} clips x {len(C.FOCUS_LEVELS)} focus levels (Abbe, {sim.Simulator().n_source} source points)")
    aerial = simulate(masks)
    t2 = time.time()
    log("Labelling process-window defects")
    flags = hotspot_labels(masks, aerial)
    t3 = time.time()
    meta = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"), generator="litho.data_gen", simulator="litho.simulator.Simulator (Abbe)",
        wavelength_nm=C.WAVELENGTH, na=C.NA, n_immersion=C.N_IMMERSION, sigma=(C.SIGMA_IN, C.SIGMA_OUT),
        source_points=sim.Simulator().n_source, mask_grid=(C.N, C.DX), aerial_grid=(32, C.N * C.DX / 32),
        resist_blur_nm=C.RESIST_BLUR, threshold=sim.anchored_threshold(),
        anchor=(C.ANCHOR_LINE, C.ANCHOR_PITCH), focus_levels_nm=C.FOCUS_LEVELS, pw_focus_nm=C.PW_FOCUS,
        pw_doses=C.PW_DOSES, defects=DEFECTS, families=C.FAMILIES, seed=C.SEED,
        seconds=dict(generate=t1 - t0, simulate=t2 - t1, label=t3 - t2), python=platform.python_version(),
        torch=torch.__version__, numpy=np.__version__,
    )
    np.savez_compressed(path, masks=np.packbits(masks, axis=-1), family=fam, seed=seeds, params=params, defects=flags,
                        focus_levels=np.array(C.FOCUS_LEVELS), meta=json.dumps(meta))
    for j, z in enumerate(C.FOCUS_LEVELS):
        np.savez_compressed(aerial_path(path, z), aerial=aerial[:, j].astype(np.float16))
    log(f"Saved {path} and {len(C.FOCUS_LEVELS)} aerial-image files in {time.time() - t0:.0f} s")
    return meta


# ----------------------------------------------------------------------------------------------
# Loading and splits
# ----------------------------------------------------------------------------------------------
class Dataset:
    """In-memory dataset. masks (n, 128, 128) uint8; aerial (n, n_focus, 32, 32) float32."""

    def __init__(self, path=C.DATASET_PATH):
        expected = [path] + [aerial_path(path, z) for z in C.FOCUS_LEVELS]
        missing = [str(p) for p in expected if not p.exists()]
        if missing:
            raise FileNotFoundError("Dataset file(s) missing: " + ", ".join(missing)
                                    + ". Run `python scripts/1_prepare_data.py` to generate them.")
        d = np.load(path, allow_pickle=False)
        self.masks = np.unpackbits(d["masks"], axis=-1)[..., :C.N]
        self.family = d["family"].astype(np.int64)
        self.seed = d["seed"]
        self.params = d["params"]
        self.defects = d["defects"]
        self.focus_levels = tuple(float(z) for z in d["focus_levels"])
        self.aerial = np.empty((len(self.masks), len(self.focus_levels), 32, 32), np.float32)
        for j, z in enumerate(self.focus_levels):
            self.aerial[:, j] = np.load(aerial_path(path, z), allow_pickle=False)["aerial"]
        self.meta = json.loads(str(d["meta"]))
        self.hotspot = self.defects.any(axis=(1, 2, 3))
        self._bl = None

    def __len__(self):
        return len(self.masks)

    @property
    def mask_bl(self):
        """Band-limited (32 x 32) mask: every mask frequency the optics can pass; surrogate input."""
        if self._bl is None:
            self._bl = np.concatenate([sim.band_limited_mask(self.masks[i:i + 1000].astype(np.float32), 32)
                                       for i in range(0, len(self), 1000)])
        return self._bl

    def mask_gray(self, idx):
        """2 x 2 area-averaged (64 x 64, 16 nm) mask: input of the hotspot classifier."""
        m = self.masks[idx].astype(np.float32)
        return m.reshape(*m.shape[:-2], 64, 2, 64, 2).mean(axis=(-3, -1))


def splits(ds, seed=C.SEED):
    """Index arrays for every split. Grouping unit = clip: all focus/dose conditions of a clip stay together.

    S1  random 70/15/15, stratified by family (in-distribution)
    S2  train/val on F1, F2, F4 clips of S1-train/val; test on F3 + F5 clips of S1-test (never-seen families)
    S2c size-matched control: random subset of S1-train with as many clips as S2-train (all families)
    S3  same clips as S1, but training uses |focus| <= 45 nm; test at 60-90 nm (process extrapolation)
    """
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for f in range(len(C.FAMILIES)):
        idx = rng.permutation(np.flatnonzero(ds.family == f))
        a, b = int(0.70 * len(idx)), int(0.85 * len(idx))
        tr.append(idx[:a]); va.append(idx[a:b]); te.append(idx[b:])
    tr, va, te = (np.sort(np.concatenate(x)) for x in (tr, va, te))
    seen = np.isin(ds.family, [0, 1, 3])
    s2_tr, s2_va, s2_te = tr[seen[tr]], va[seen[va]], te[~seen[te]]
    s2c_tr = np.sort(rng.choice(tr, size=len(s2_tr), replace=False))
    return dict(S1=dict(train=tr, val=va, test=te), S2=dict(train=s2_tr, val=s2_va, test=s2_te),
                S2c=dict(train=s2c_tr, val=va, test=s2_te))


def leakage_report(ds, sp):
    """Group-leakage checks: no clip index or identical mask shared between train and test."""
    h = np.array([hashlib.sha1(np.packbits(m).tobytes()).hexdigest() for m in ds.masks])
    rep = {}
    for name, s in sp.items():
        rep[name] = dict(
            n_train=int(len(s["train"])), n_val=int(len(s["val"])), n_test=int(len(s["test"])),
            index_overlap=int(len(np.intersect1d(s["train"], s["test"])) + len(np.intersect1d(s["val"], s["test"]))),
            mask_hash_overlap=int(len(np.intersect1d(h[s["train"]], h[s["test"]]))),
        )
    return rep


def pick_per_family(idx, family, n_per_family, seed):
    """Sorted random subset of `idx` with n_per_family clips of every family."""
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(idx[family[idx] == f], n_per_family, replace=False)
                                   for f in range(len(C.FAMILIES))]))


def cached_features(ds, path=C.DATA_DIR / "features.npy"):
    """Layout-feature matrix of every clip, cached next to the dataset."""
    if path.exists():
        return np.load(path)
    F = feature_matrix(ds.masks)
    np.save(path, F)
    return F
