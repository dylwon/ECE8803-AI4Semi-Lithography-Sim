"""Stage: modeling - network architectures, training, inference and checkpoints.

Forward surrogates (mask + process condition -> aerial image): FNO and U-Net with FiLM conditioning, the
plain CNN baseline (B2) and the 4-parameter Gaussian baseline (B1). Hotspot classifier: a small ResNet.
The learned-OPC network lives in mask_correction.py with the rest of mask optimization.
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from . import simulator as sim

DOSE_SCALE = 0.10           # conditioning: c = (|focus| / 90 nm, (dose - 1) / 0.10)


# ==============================================================================================
# Building blocks
# ==============================================================================================
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FiLM(nn.Module):
    """Feature-wise linear modulation (Perez et al., 2018): h -> h * (1 + gamma(c)) + beta(c).

    The last layer is zero-initialised, so the block starts as the identity.
    """

    def __init__(self, cond_dim, channels, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.GELU(), nn.Linear(hidden, 2 * channels))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h, c):
        gamma, beta = self.net(c).chunk(2, dim=1)
        return h * (1 + gamma[..., None, None]) + beta[..., None, None]


class BandLimit(nn.Module):
    """Physics projection: keep only spatial frequencies |f| <= 2 NA / lambda (14.3 cycles per clip).

    Every aerial (and latent) image of the scalar imaging model lives in this band, so projecting the
    network output onto it removes error that cannot be physical. Works for any grid size.
    """

    def __init__(self, cutoff_cycles=2 * C.NA / C.WAVELENGTH * C.N * C.DX):
        super().__init__()
        self.cutoff = cutoff_cycles
        self._masks = {}

    def keep(self, n, device):
        if n not in self._masks:
            k = torch.fft.fftfreq(n, d=1.0 / n)
            self._masks[n] = ((k[:, None] ** 2 + k[None, :] ** 2) <= self.cutoff ** 2 * (1 + 1e-6)).float()
        return self._masks[n].to(device)

    def forward(self, x):
        return torch.fft.ifft2(torch.fft.fft2(x) * self.keep(x.shape[-1], x.device)).real


def expand_cond(x, c):
    """Append the condition vector as constant input channels."""
    return torch.cat([x, c[:, :, None, None].expand(-1, -1, *x.shape[-2:])], dim=1)


# ==============================================================================================
# Fourier Neural Operator (Li et al., ICLR 2021) with FiLM process conditioning.
# The aerial image only contains |k| <= 2NA/lambda * L = 14.3 cycles per clip, so 16 retained
# Fourier modes per axis cover the entire output band.
# ==============================================================================================
class SpectralConv2d(nn.Module):
    def __init__(self, cin, cout, modes):
        super().__init__()
        self.cout, self.modes = cout, modes
        scale = 1.0 / (cin * cout)
        self.w_pos = nn.Parameter(scale * torch.randn(cin, cout, modes, modes, dtype=torch.cfloat))
        self.w_neg = nn.Parameter(scale * torch.randn(cin, cout, modes, modes, dtype=torch.cfloat))

    def forward(self, x):
        b, _, h, w = x.shape
        m = self.modes
        xf = torch.fft.rfft2(x)
        out = torch.zeros(b, self.cout, h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :m, :m], self.w_pos)
        out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -m:, :m], self.w_neg)
        return torch.fft.irfft2(out, s=(h, w))


class FNO(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, width=32, modes=16, layers=4, cond_dim=1, cond="film",
                 band_limit=True):
        super().__init__()
        self.cond = cond
        self.lift = nn.Conv2d(in_ch + (cond_dim if cond == "channel" else 0), width, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(width, width, modes) for _ in range(layers))
        self.pointwise = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.films = nn.ModuleList(FiLM(cond_dim, width) for _ in range(layers)) if cond == "film" else None
        self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, out_ch, 1))
        self.band = BandLimit() if band_limit else None

    def forward(self, x, c):
        if self.cond == "channel":
            x = expand_cond(x, c)
        h = self.lift(x)
        last = len(self.spectral) - 1
        for i, (sc, pw) in enumerate(zip(self.spectral, self.pointwise)):
            z = sc(h) + pw(h)
            if self.films is not None:
                z = self.films[i](z, c)
            h = F.gelu(z) if i < last else z
        y = self.proj(h)
        return self.band(y) if self.band is not None else y


# ==============================================================================================
# U-Net (Ronneberger et al., 2015) with circular padding and FiLM process conditioning
# ==============================================================================================
def conv3(cin, cout):
    # circular padding: the clip is one period of a tiled layout, exactly like the FFT simulator
    return nn.Conv2d(cin, cout, 3, padding=1, padding_mode="circular")


class Block(nn.Module):
    def __init__(self, cin, cout, cond_dim, film):
        super().__init__()
        self.c1, self.n1 = conv3(cin, cout), nn.GroupNorm(8, cout)
        self.c2, self.n2 = conv3(cout, cout), nn.GroupNorm(8, cout)
        self.film = FiLM(cond_dim, cout) if film else None
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = F.gelu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        if self.film is not None:
            h = self.film(h, c)
        return F.gelu(h + self.skip(x))


class UNet(nn.Module):
    """Image-to-image surrogate.

    cond: 'film' (FiLM in every block), 'channel' (condition appended as input channels) or 'none'.
    band_limit: project the output onto |f| <= 2NA/lambda (aerial-image targets only).
    """

    def __init__(self, in_ch=1, out_ch=1, base=16, depth=3, cond_dim=1, cond="film", band_limit=True):
        super().__init__()
        self.cond, film = cond, cond == "film"
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.inc = Block(in_ch + (cond_dim if cond == "channel" else 0), ch[0], cond_dim, film)
        self.downs = nn.ModuleList(Block(ch[i], ch[i + 1], cond_dim, film) for i in range(depth))
        self.ups = nn.ModuleList(Block(ch[i + 1] + ch[i], ch[i], cond_dim, film) for i in reversed(range(depth)))
        self.head = nn.Conv2d(ch[0], out_ch, 1)
        self.band = BandLimit() if band_limit else None

    def forward(self, x, c):
        if self.cond == "channel":
            x = expand_cond(x, c)
        h = self.inc(x, c)
        skips = [h]
        for blk in self.downs:
            h = blk(F.avg_pool2d(h, 2), c)
            skips.append(h)
        skips.pop()
        for blk in self.ups:
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = blk(torch.cat([h, skips.pop()], dim=1), c)
        y = self.head(h)
        return self.band(y) if self.band is not None else y


# ==============================================================================================
# Baselines (B1 Gaussian, B2 CNN), end-to-end resist head and the hotspot classifier
# ==============================================================================================
class GaussianModel(nn.Module):
    """B1 simple model: I = a * (G_sigma(z) * m) + b with sigma(z)^2 = s0^2 + (c z)^2 (4 parameters)."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(0.0))
        self.log_s0 = nn.Parameter(torch.tensor(math.log(25.0)))
        self.c = nn.Parameter(torch.tensor(0.2))

    def forward(self, x, c):
        n = x.shape[-1]
        f = torch.fft.fftfreq(n, d=C.N * C.DX / n)
        f2 = f[:, None] ** 2 + f[None, :] ** 2
        s2 = torch.exp(2 * self.log_s0) + (self.c * c[:, 0] * C.FOCUS_MAX) ** 2
        g = torch.exp(-2 * math.pi ** 2 * s2[:, None, None] * f2)
        return (self.a * torch.fft.ifft2(torch.fft.fft2(x[:, 0]) * g).real + self.b)[:, None]


class SmallCNN(nn.Module):
    """B2: four 5x5 circular convolutions (receptive field 17 px = 272 nm), condition as input channels."""

    def __init__(self, in_ch=1, out_ch=1, width=32, layers=4, cond_dim=1, band_limit=True):
        super().__init__()
        chans = [in_ch + cond_dim] + [width] * (layers - 1)
        self.body = nn.ModuleList(nn.Conv2d(a, b, 5, padding=2, padding_mode="circular")
                                  for a, b in zip(chans[:-1], chans[1:]))
        self.head = nn.Conv2d(width, out_ch, 5, padding=2, padding_mode="circular")
        self.band = BandLimit() if band_limit else None

    def forward(self, x, c):
        h = expand_cond(x, c)
        for conv in self.body:
            h = F.gelu(conv(h))
        y = self.head(h)
        return self.band(y) if self.band is not None else y


class ShuffleHead(nn.Module):
    """End-to-end resist model: 4 output channels at 32 x 32 -> pixel shuffle -> 64 x 64 logits."""

    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, x, c):
        return F.pixel_shuffle(self.body(x, c), 2)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, padding_mode="circular", bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, padding_mode="circular", bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.skip(x))


class HotspotCNN(nn.Module):
    """Small ResNet-style classifier: 64 x 64 (16 nm) gray mask -> hotspot logit.

    Stride-2 stem keeps it cheap on CPU; global max + average pooling, because a single local bridge
    or break makes the whole clip a hotspot.
    """

    def __init__(self, in_ch=1, width=16):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(in_ch, w, 3, 2, 1, padding_mode="circular", bias=False),
                                  nn.BatchNorm2d(w), nn.ReLU())
        self.layers = nn.Sequential(ResBlock(w, w, 1), ResBlock(w, 2 * w, 2), ResBlock(2 * w, 4 * w, 2),
                                    ResBlock(4 * w, 4 * w, 2))
        self.fc = nn.Linear(8 * w, 1)

    def forward(self, x):
        h = self.layers(self.stem(x))
        h = torch.cat([h.amax(dim=(-2, -1)), h.mean(dim=(-2, -1))], dim=1)
        return self.fc(h).squeeze(1)


def build_model(cfg):
    resist = cfg.get("target", "aerial") == "resist"
    kw = dict(cond_dim=2 if resist else 1, out_ch=4 if resist else 1)
    bl = cfg.get("band_limit", True) and not resist
    arch = cfg["arch"]
    if arch == "unet":
        m = UNet(base=cfg.get("width", 16), cond=cfg.get("cond", "film"), band_limit=bl, **kw)
    elif arch == "fno":
        m = FNO(width=cfg.get("width", 24), modes=cfg.get("modes", 16), cond=cfg.get("cond", "film"),
                band_limit=bl, **kw)
    elif arch == "cnn":
        m = SmallCNN(width=cfg.get("width", 32), band_limit=bl, **kw)
    elif arch == "gauss":
        return GaussianModel()
    else:
        raise ValueError(arch)
    return ShuffleHead(m) if resist else m


# ==============================================================================================
# Training helpers
# ==============================================================================================
def cond_vector(focus, dose=None):
    focus = torch.as_tensor(np.abs(np.asarray(focus, np.float32)) / C.FOCUS_MAX)
    if dose is None:
        return focus[:, None]
    return torch.stack([focus, torch.as_tensor((np.asarray(dose, np.float32) - 1) / DOSE_SCALE)], dim=1)


def d4(t, k, flip):
    """Dihedral augmentation (exact: source and pupil are symmetric under 90-degree rotations/mirrors)."""
    t = torch.rot90(t, k, dims=(-2, -1))
    return torch.flip(t, dims=(-1,)) if flip else t


def soft_printed(aerial32, dose, threshold):
    """Fraction of each 16 nm pixel that prints (computed on the exact 4 nm latent): (B, 1, 64, 64)."""
    lat = sim.resist_latent(aerial32, 256)
    return F.avg_pool2d((dose[:, None, None] * lat > threshold).float()[:, None], 4)


def contour_weights(aerial32, threshold, width=0.08, gain=4.0):
    """Up-weight pixels whose latent intensity is near the resist threshold (where contours, hence EPE, live)."""
    lat = sim.resist_latent(aerial32, aerial32.shape[-1])
    return 1 + gain * torch.exp(-((lat - threshold) / width) ** 2)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(-2, -1))
    return (1 - (2 * inter + eps) / (p.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1)) + eps)).mean()


# ==============================================================================================
# Forward surrogate training
# ==============================================================================================
DEFAULTS = dict(arch="unet", width=16, cond="film", band_limit=True, target="aerial", loss="mse", lr=2e-3,
                batch=32, steps=1200, eval_every=100, focus_max=C.FOCUS_MAX, fraction=1.0, seed=0)


def _batch(cfg, X, Y, focus, idx, fz, rng, th, augment):
    x, y = X[idx][:, None], Y[idx, fz]
    if augment:
        k, flip = int(rng.integers(4)), bool(rng.integers(2))
        x, y = d4(x, k, flip), d4(y, k, flip)
    if cfg["target"] == "resist":
        dose = torch.as_tensor(rng.uniform(C.DOSE_MIN, C.DOSE_MAX, len(idx)), dtype=torch.float32)
        return x, cond_vector(focus[fz], dose.numpy()), soft_printed(y, dose, th), y
    return x, cond_vector(focus[fz]), y[:, None], y


def _loss(cfg, pred, target, aerial, th):
    if cfg["target"] == "resist":
        return F.binary_cross_entropy_with_logits(pred, target) + dice_loss(pred, target)
    if cfg["loss"] == "contour":
        return (contour_weights(aerial, th)[:, None] * (pred - target) ** 2).mean()
    return F.mse_loss(pred, target)


def train_surrogate(cfg, ds, idx_train, idx_val, log=print):
    cfg = {**DEFAULTS, **cfg}
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    if cfg["fraction"] < 1:
        idx_train = np.sort(rng.choice(idx_train, int(round(cfg["fraction"] * len(idx_train))), replace=False))
    model = build_model(cfg)
    X, Y = torch.as_tensor(ds.mask_bl), torch.as_tensor(ds.aerial)
    focus = np.array(ds.focus_levels)
    allowed = np.flatnonzero(focus <= cfg["focus_max"] + 1e-6)
    th = sim.anchored_threshold()
    vr = np.random.default_rng(1234)
    v_idx = vr.choice(idx_val, size=min(512, len(idx_val)), replace=False)
    v_fz = vr.choice(allowed, size=len(v_idx))
    v_batches = [_batch(cfg, X, Y, focus, v_idx[i:i + 128], v_fz[i:i + 128], vr, th, False)
                 for i in range(0, len(v_idx), 128)]

    def val_loss():
        model.eval()
        with torch.no_grad():
            tot = sum(_loss(cfg, model(x, c), t, a, th).item() * len(x) for x, c, t, a in v_batches)
        model.train()
        return tot / len(v_idx)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    steps, warm = cfg["steps"], max(1, min(100, cfg["steps"] // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    best, best_state, hist, t0 = float("inf"), None, [], time.time()
    for step in range(steps):
        idx = rng.choice(idx_train, cfg["batch"])
        fz = rng.choice(allowed, cfg["batch"])
        x, c, t, a = _batch(cfg, X, Y, focus, idx, fz, rng, th, cfg["arch"] != "gauss")
        loss = _loss(cfg, model(x, c), t, a, th)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step + 1) % cfg["eval_every"] == 0 or step == steps - 1:
            v = val_loss()
            hist.append(dict(step=step + 1, train=float(loss.item()), val=float(v), seconds=time.time() - t0))
            if v < best:
                best, best_state = v, copy.deepcopy(model.state_dict())
            log(f"  step {step + 1:5d}  train {loss.item():.3e}  val {v:.3e}  ({time.time() - t0:.0f} s)")
    model.load_state_dict(best_state)
    model.eval()
    info = dict(best_val=float(best), seconds=float(time.time() - t0), params=int(count_params(model)),
                n_train_clips=int(len(idx_train)), history=hist)
    return model, cfg, info


@torch.no_grad()
def predict(model, cfg, mask_bl, focus, dose=None, batch=256):
    """Aerial image (n, 32, 32), or end-to-end resist logits (n, 64, 64) when cfg target == 'resist'.

    `dose` is an input of the end-to-end resist models only. Aerial-image models ignore it: their dose is applied
    analytically afterwards (printed = dose * latent > threshold).
    """
    mask_bl = np.asarray(mask_bl, np.float32)
    n = len(mask_bl)
    focus = np.broadcast_to(np.asarray(focus, np.float32), (n,))
    if cfg.get("target", "aerial") == "resist":
        dose = np.broadcast_to(np.asarray(1.0 if dose is None else dose, np.float32), (n,))
    else:
        dose = None
    outs = []
    for i in range(0, n, batch):
        c = cond_vector(focus[i:i + batch], None if dose is None else dose[i:i + batch])
        outs.append(model(torch.as_tensor(mask_bl[i:i + batch])[:, None], c)[:, 0].numpy())
    return np.concatenate(outs)


# ==============================================================================================
# Hotspot classifier training
# ==============================================================================================
def train_hotspot(ds, idx_train, idx_val, steps=1500, batch=64, lr=1e-3, seed=0, log=print):
    from sklearn.metrics import average_precision_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.as_tensor(ds.mask_gray(np.arange(len(ds))))
    y = torch.as_tensor(ds.hotspot.astype(np.float32))
    pos = float(y[idx_train].mean())
    model = HotspotCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
    best, best_state, hist, t0 = -1.0, None, [], time.time()
    for step in range(steps):
        idx = rng.choice(idx_train, batch)
        k, flip = int(rng.integers(4)), bool(rng.integers(2))
        loss = crit(model(d4(X[idx][:, None], k, flip)), y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0 or step == steps - 1:
            ap = average_precision_score(ds.hotspot[idx_val], predict_hotspot(model, ds, idx_val))
            hist.append(dict(step=step + 1, train=float(loss.item()), val_pr_auc=float(ap)))
            if ap > best:
                best, best_state = ap, copy.deepcopy(model.state_dict())
            log(f"  step {step + 1:5d}  loss {loss.item():.3f}  val PR-AUC {ap:.3f}  ({time.time() - t0:.0f} s)")
    model.load_state_dict(best_state)
    model.eval()
    return model, dict(best_val_pr_auc=float(best), seconds=float(time.time() - t0),
                       params=int(count_params(model)), history=hist)


@torch.no_grad()
def predict_hotspot(model, ds_or_gray, idx=None, batch=512):
    """Hotspot probability; accepts a Dataset + indices or an array of 64 x 64 gray masks."""
    was = model.training
    model.eval()
    gray = ds_or_gray.mask_gray(idx) if idx is not None else np.asarray(ds_or_gray, np.float32)
    out = np.concatenate([torch.sigmoid(model(torch.as_tensor(gray[i:i + batch])[:, None])).numpy()
                          for i in range(0, len(gray), batch)])
    model.train(was)
    return out


# ==============================================================================================
# Checkpoints (weights_only loading: no arbitrary pickle execution)
# ==============================================================================================
def save(model, cfg, info, name):
    C.ensure_dirs()
    torch.save(dict(cfg=cfg, info=info, state=model.state_dict()), C.CKPT_DIR / f"{name}.pt")


def load(name):
    ck = torch.load(C.CKPT_DIR / f"{name}.pt", map_location="cpu", weights_only=True)
    arch = ck["cfg"].get("arch")
    if arch == "hotspot":
        model = HotspotCNN()
    elif arch == "opcnet":
        from .mask_correction import OPCNet
        model = OPCNet()
    else:
        model = build_model(ck["cfg"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model, ck["cfg"], ck["info"]
