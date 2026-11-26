"""Stage: application - mask optimization: rule-based OPC, process-window-aware ILT and learned (one-shot) OPC.

ILT follows the pixel-based inverse-imaging formulation of Poonawala & Milanfar (2007): a sigmoid
relaxation of the mask and of the resist threshold, optimized by gradient descent through a
differentiable imaging model (here SOCS kernels of the Abbe source, i.e. the Hopkins/Cobb form).
Every final mask is binarized and signed off with the full Abbe simulator.
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from . import config as C
from . import data_gen as data, simulator as sim
from .models import UNet

PW_CONDITIONS = ((0.0, 1.00, 2.0), (0.0, 0.95, 1.0), (0.0, 1.05, 1.0),
                 (60.0, 1.00, 1.0), (60.0, 0.95, 1.0), (60.0, 1.05, 1.0))   # (focus nm, dose, weight)
NOMINAL_ONLY = ((0.0, 1.00, 1.0),)


class LithoModel:
    """Differentiable litho model for optimization: SOCS imaging + diffused, sigmoid-relaxed resist."""

    def __init__(self, k=24, steepness=50.0):
        self.sim = sim.Simulator(n_out=32)
        self.k, self.beta = k, steepness
        self.th = sim.anchored_threshold()

    def latent(self, mask, focus, spec=None):
        return sim.resist_latent(self.sim.aerial_socs(mask, focus, self.k, spec=spec), C.N)

    def soft_print(self, mask, focus, dose):
        return torch.sigmoid(self.beta * (dose * self.latent(mask, focus) - self.th))

    def litho_loss(self, m, target, conditions):
        """Weighted squared error between the relaxed print and the target over all conditions
        (one mask FFT and one latent image per focus value; dose is analytic)."""
        spec = self.sim.spectrum(m)
        loss = 0.0
        for focus in sorted({c[0] for c in conditions}):
            lat = self.latent(m, focus, spec)
            for f, dose, w in conditions:
                if f == focus:
                    loss = loss + w * ((torch.sigmoid(self.beta * (dose * lat - self.th)) - target) ** 2).mean()
        return loss


def tv(m):
    return (m[..., 1:, :] - m[..., :-1, :]).abs().mean() + (m[..., :, 1:] - m[..., :, :-1]).abs().mean()


def ilt(targets, litho=None, init=None, iters=150, lr=0.2, conditions=PW_CONDITIONS, tv_weight=0.02,
        binary_weight=0.05, log_every=0, log=print):
    """Pixel ILT on a batch of (B, 128, 128) targets. Returns binary masks (B, 128, 128) uint8 + loss history.

    Mask m = sigmoid(theta), initialised at the target (theta = +/-4). Loss = litho loss over the process
    conditions + TV (mask complexity) + a discreteness penalty 4 m (1 - m) that keeps the optimized gray
    mask close to the binary mask that is finally written.
    """
    litho = litho or LithoModel()
    t = torch.as_tensor(np.asarray(targets, np.float32))
    theta0 = 4.0 * (2 * t - 1) if init is None else torch.as_tensor(np.asarray(init, np.float32))
    theta = theta0.clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    hist = []
    for it in range(iters):
        m = torch.sigmoid(theta)
        loss = tv_weight * tv(m) + binary_weight * (4 * m * (1 - m)).mean() + litho.litho_loss(m, t, conditions)
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss.detach()))
        if log_every and (it + 1) % log_every == 0:
            log(f"    ILT iter {it + 1}: loss {hist[-1]:.4f}")
    return (torch.sigmoid(theta) > 0.5).numpy().astype(np.uint8), hist


def batched_ilt(targets, litho, batch=25, init=None, **kw):
    """ILT over many targets in batches of `batch` clips; returns the binary masks."""
    out = [ilt(targets[i:i + batch], litho, init=None if init is None else init[i:i + batch], **kw)[0]
           for i in range(0, len(targets), batch)]
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------
# Rule-based OPC (engineering reference): global bias + line-end extension
# ----------------------------------------------------------------------------------------------
def rule_opc(target, bias_px=1, end_px=2, keep_px=6, min_width_px=5, line_end_px=15):
    """Space/width-aware rule table. Side edges move by bias_px (negative = shrink) and line ends
    (edges <= 120 nm) by bias_px + end_px; growth only where >= keep_px (48 nm) of space remains in front of
    the edge, shrinking only where >= min_width_px (40 nm) of feature remains."""
    t = np.asarray(target, bool)
    m = t.copy()
    s = data.edge_samples(t, step=1, corner_px=0, line_end_px=line_end_px)
    oy = np.floor(s["y"] + 0.5 * s["ny"]).astype(int)                  # first pixel outside the edge
    ox = np.floor(s["x"] + 0.5 * s["nx"]).astype(int)
    ny, nx = s["ny"].astype(int), s["nx"].astype(int)
    steps = np.arange(24)
    py = np.clip(oy[:, None] + ny[:, None] * steps, 0, C.N - 1)        # walking outwards
    px = np.clip(ox[:, None] + nx[:, None] * steps, 0, C.N - 1)
    iy = np.clip(oy[:, None] - ny[:, None] * (steps + 1), 0, C.N - 1)  # walking inwards
    ix = np.clip(ox[:, None] - nx[:, None] * (steps + 1), 0, C.N - 1)
    hit, inside = t[py, px], t[iy, ix]
    space = np.where(hit.any(1), hit.argmax(1), len(steps))
    width = np.where((~inside).any(1), (~inside).argmax(1), len(steps))
    amount = np.where(s["kind"] == 1, bias_px + end_px, bias_px)
    grow = (amount > 0) & (space >= amount + keep_px)
    shrink = (amount < 0) & (width >= min_width_px - 2 * amount)
    for k in range(int(np.abs(amount).max(initial=0))):
        g = grow & (amount > k)
        m[py[g, k], px[g, k]] = True
        sh = shrink & (-amount > k)
        m[iy[sh, k], ix[sh, k]] = False
    return m.astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# Learned OPC: one forward pass predicts the ILT mask (GAN-OPC / Neural-ILT idea, supervised by ILT)
# ----------------------------------------------------------------------------------------------
class OPCNet(nn.Module):
    """64 x 64 gray target -> U-Net -> pixel shuffle -> 128 x 128 mask logits, residual on the target."""

    def __init__(self, base=16):
        super().__init__()
        self.body = UNet(in_ch=1, out_ch=4, base=base, cond="none", band_limit=False)

    def forward(self, target):
        gray = F.avg_pool2d(target[:, None], 2)
        delta = F.pixel_shuffle(self.body(gray, None), 2)[:, 0]
        return 4.0 * (2 * target - 1) + delta


def train_opcnet(targets, masks, val_targets, val_masks, steps=800, batch=16, lr=2e-3, seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T, M = torch.as_tensor(targets, dtype=torch.float32), torch.as_tensor(masks, dtype=torch.float32)
    VT, VM = torch.as_tensor(val_targets, dtype=torch.float32), torch.as_tensor(val_masks, dtype=torch.float32)
    net = OPCNet()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    best, best_state, t0 = float("inf"), None, time.time()
    for step in range(steps):
        idx = rng.choice(len(T), batch)
        k, flip = int(rng.integers(4)), bool(rng.integers(2))
        tt, mm = torch.rot90(T[idx], k, (-2, -1)), torch.rot90(M[idx], k, (-2, -1))
        if flip:
            tt, mm = tt.flip(-1), mm.flip(-1)
        loss = F.binary_cross_entropy_with_logits(net(tt), mm)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 100 == 0 or step == steps - 1:
            net.eval()
            with torch.no_grad():
                v = float(F.binary_cross_entropy_with_logits(net(VT), VM))
            net.train()
            if v < best:
                best, best_state = v, {k_: v_.clone() for k_, v_ in net.state_dict().items()}
            log(f"  OPCNet step {step + 1}: train {loss.item():.4f} val {v:.4f} ({time.time() - t0:.0f} s)")
    net.load_state_dict(best_state)
    net.eval()
    return net, dict(best_val_bce=best, seconds=time.time() - t0)


@torch.no_grad()
def learned_opc(net, targets, return_logits=False):
    logits = net(torch.as_tensor(np.asarray(targets, np.float32)))
    return logits.numpy() if return_logits else (logits > 0).numpy().astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# Sign-off evaluation with the full Abbe simulator
# ----------------------------------------------------------------------------------------------
def signoff(targets, masks, simulator=None, pw_focus=(0.0, 60.0), pw_doses=(0.95, 1.05)):
    """Per-clip EPE (nominal), PV band, PW defects and mask complexity of binary masks."""
    simulator = simulator or sim.Simulator(n_out=32)
    th = sim.anchored_threshold()
    rows = []
    with torch.no_grad():
        mt = torch.as_tensor(np.asarray(masks, np.float32))
        nominal = simulator.aerial(mt, 0.0).numpy()
        corners = {z: (nominal if z == 0 else simulator.aerial(mt, z).numpy()) for z in pw_focus}
    for i, (t, m) in enumerate(zip(targets, masks)):
        s = data.edge_samples(t)
        lat256 = sim.resist_latent(nominal[i], 256)
        e = data.epe(lat256, s, 1.0, th)
        ae = np.abs(e[s["kind"] != 2])
        if ae.size == 0:          # only corner sites (tiny features): no EPE statistics
            ae = np.full(1, np.nan)
        lat = {z: sim.resist_latent(corners[z][i], C.N) for z in pw_focus}
        lat_nominal = lat[0.0] if 0.0 in lat else sim.resist_latent(nominal[i], C.N)
        prints = [d * lat[z] > th for z in pw_focus for d in pw_doses]
        pv_band = (np.logical_or.reduce(prints) & ~np.logical_and.reduce(prints)).sum() * C.DX ** 2
        pw = np.stack([data.defects(t, p) for p in prints])
        _, n_frag = ndimage.label(m)
        perim = np.abs(np.diff(m.astype(np.int8), axis=0)).sum() + np.abs(np.diff(m.astype(np.int8), axis=1)).sum()
        rows.append(dict(epe_mean=float(ae.mean()), epe_p95=float(np.percentile(ae, 95)),
                         epe_viol=int((ae > 10).sum()), pv_band_nm2=float(pv_band),
                         pw_defect=bool(pw.any()), nominal_defect=bool(data.defects(t, lat_nominal > th).any()),
                         fragments=int(n_frag), perimeter_um=float(perim * C.DX / 1000)))
    return rows
