"""Partially coherent lithography simulator: Abbe / Hopkins-SOCS imaging + threshold resist.

Conventions
-----------
* A mask is a (128, 128) array on an 8 nm grid; 1 = clear opening (dark-field mask, positive tone).
* The clip is one period of an infinitely tiled layout, so FFT imaging is exact (no edge artifact).
* Pixel j is centred at (j + 0.5) * dx. Fourier resampling keeps sample 0 fixed, so on a grid that is
  r times finer than the mask grid, index q corresponds to mask-pixel coordinate q / r.
* The scalar thin-mask aerial image is band-limited to 2 NA / lambda (14.3 cycles per clip), so it is
  computed exactly on a 64 x 64 (16 nm) grid and Fourier-interpolated whenever finer sampling is needed.
"""
import functools

import numpy as np
import torch

from . import config as C


# ----------------------------------------------------------------------------------------------
# Source, pupil and the NumPy reference simulator
# ----------------------------------------------------------------------------------------------
def source_points(n=C.SOURCE_N, sigma_in=C.SIGMA_IN, sigma_out=C.SIGMA_OUT, sub=16):
    """Area-weighted source sampling: centres of an n x n cell grid over the source (sigma units)
    and each cell's fractional overlap with the annulus sigma_in <= |s| <= sigma_out."""
    d = 2 * sigma_out / n
    c = -sigma_out + d * (np.arange(n) + 0.5)
    sx, sy = np.meshgrid(c, c)
    o = ((np.arange(sub) + 0.5) / sub - 0.5) * d
    ox, oy = np.meshgrid(o, o)
    r = np.hypot(sx[..., None, None] + ox, sy[..., None, None] + oy)
    w = ((r <= sigma_out) & (r >= sigma_in)).mean(axis=(-1, -2))
    keep = w > 0
    return sx[keep], sy[keep], w[keep] / w[keep].sum()


def pupil(fx, fy, focus, paraxial=False):
    """Circular pupil (cut-off NA/lambda) with a defocus phase; fx, fy in cycles/nm, focus in nm."""
    rho2 = fx ** 2 + fy ** 2
    inside = rho2 <= (C.NA / C.WAVELENGTH) ** 2
    k0 = C.N_IMMERSION / C.WAVELENGTH
    if paraxial:
        phase = -np.pi * focus * rho2 / k0
    else:  # exact axial phase in the immersion medium: 2*pi*z*(sqrt(n^2/lambda^2 - rho^2) - n/lambda)
        phase = 2 * np.pi * focus * (np.sqrt(np.maximum(k0 ** 2 - rho2, 0.0)) - k0)
    return inside * np.exp(1j * phase)


def aerial_image_np(mask, focus=0.0, n_src=C.SOURCE_N, dx=C.DX, sigma=(C.SIGMA_IN, C.SIGMA_OUT),
                    pupils=None):
    """Reference Abbe imaging of one square clip on its own grid (plain NumPy, 'textbook' simulator)."""
    n = mask.shape[0]
    f = np.fft.fftfreq(n, d=dx)
    fx, fy = np.meshgrid(f, f)
    spec = np.fft.fft2(mask)
    sx, sy, w = source_points(n_src, *sigma)
    if pupils is None:
        a = C.NA / C.WAVELENGTH
        pupils = [pupil(fx + u * a, fy + v * a, focus) for u, v in zip(sx, sy)]
    img = np.zeros(mask.shape)
    for p, wk in zip(pupils, w):
        img += wk * np.abs(np.fft.ifft2(spec * p)) ** 2
    return img


# ----------------------------------------------------------------------------------------------
# Batched, differentiable PyTorch simulator
# ----------------------------------------------------------------------------------------------
class Simulator:
    """Abbe imaging in PyTorch; returns the exact aerial image on the 64 x 64 output grid.

    mask (B, 128, 128) -> FFT -> crop to the 64 x 64 band (every frequency the lens can pass)
    -> multiply by each shifted pupil -> IFFT -> |.|^2 -> average over source points.
    Differentiable w.r.t. the mask, so it also drives inverse lithography (mask_correction.py).
    """

    def __init__(self, n_src=C.SOURCE_N, n=C.N, dx=C.DX, n_out=C.N_OUT, chunk=48):
        self.n, self.dx, self.n_out, self.chunk = n, dx, n_out, chunk
        self.sx, self.sy, w = source_points(n_src)
        self.w = torch.tensor(w, dtype=torch.float32)
        k = np.fft.fftfreq(n_out, d=1.0 / n_out).astype(np.int64)
        self.kidx = torch.tensor(np.where(k < 0, k + n, k))
        f = k / (n * dx)
        self.fx, self.fy = np.meshgrid(f, f)
        self.scale = (n_out / n) ** 4
        self._pupils, self._socs = {}, {}

    @property
    def n_source(self):
        return len(self.sx)

    def pupils(self, focus):
        key = round(float(focus), 6)
        if key not in self._pupils:
            a = C.NA / C.WAVELENGTH
            stack = np.stack([pupil(self.fx + u * a, self.fy + v * a, key) for u, v in zip(self.sx, self.sy)])
            self._pupils[key] = torch.tensor(stack, dtype=torch.complex64)
        return self._pupils[key]

    def spectrum(self, masks):
        spec = torch.fft.fft2(torch.as_tensor(masks, dtype=torch.float32))
        return spec[..., self.kidx, :][..., :, self.kidx]

    def aerial(self, masks, focus=0.0):
        """masks: (B, 128, 128) or (128, 128) in [0, 1]. Returns the aerial image (B, 64, 64)."""
        spec = self.spectrum(masks)
        if spec.dim() == 2:
            spec = spec[None]
        P = self.pupils(focus)
        out = 0.0
        for part, w in zip(P.split(self.chunk), self.w.split(self.chunk)):
            field = torch.fft.ifft2(spec[:, None] * part[None])
            out = out + ((field.real ** 2 + field.imag ** 2) * w[None, :, None, None]).sum(1)
        return out * self.scale

    def socs(self, focus, k=None):
        """Hopkins TCC of the sampled source decomposed into coherent kernels (SOCS).

        TCC = A^H A with A[s, f] = sqrt(w_s) P(f + s); the SVD A = U S V^H gives kernels phi_k = V^H[k]
        and weights S_k^2, so I = sum_k S_k^2 |IFFT(phi_k * M)|^2 (exact when k = rank).
        """
        key = round(float(focus), 6)
        if key not in self._socs:
            P = self.pupils(focus).reshape(self.n_source, -1).to(torch.complex128)
            keep = P.abs().sum(0) > 0
            A = P[:, keep] * self.w.to(torch.float64).sqrt()[:, None]
            _, s, vh = torch.linalg.svd(A, full_matrices=False)
            kern = torch.zeros(len(s), P.shape[1], dtype=torch.complex128)
            kern[:, keep] = vh
            self._socs[key] = (kern.reshape(-1, self.n_out, self.n_out).to(torch.complex64),
                               (s ** 2).to(torch.float32))
        kern, w = self._socs[key]
        return (kern, w) if k is None else (kern[:k], w[:k])

    def aerial_socs(self, masks, focus=0.0, k=12, spec=None):
        """SOCS imaging; pass a precomputed `spec` (from .spectrum) to reuse one mask FFT across focus values."""
        spec = self.spectrum(masks) if spec is None else spec
        if spec.dim() == 2:
            spec = spec[None]
        kern, w = self.socs(focus, k)
        field = torch.fft.ifft2(spec[:, None] * kern[None])
        return ((field.real ** 2 + field.imag ** 2) * w[None, :, None, None]).sum(1) * self.scale


@functools.lru_cache(maxsize=4)
def default_simulator(n_src=C.SOURCE_N):
    return Simulator(n_src=n_src)


# ----------------------------------------------------------------------------------------------
# Fourier resampling and resist
# ----------------------------------------------------------------------------------------------
def _resize_spectrum(spec, n_new):
    """Zero-pad or crop an (unshifted) n x n spectrum to n_new x n_new; returns the real image."""
    n = spec.shape[-1]
    s = torch.fft.fftshift(spec, dim=(-2, -1))
    if n_new >= n:
        o = (n_new - n) // 2
        out = torch.zeros(*s.shape[:-2], n_new, n_new, dtype=s.dtype)
        out[..., o:o + n, o:o + n] = s
    else:
        o = (n - n_new) // 2
        out = s[..., o:o + n_new, o:o + n_new]
    return torch.fft.ifft2(torch.fft.ifftshift(out, dim=(-2, -1))).real * (n_new / n) ** 2


def fourier_resample(img, n_new):
    """Exact resampling of a band-limited periodic image (last two dims)."""
    is_np = isinstance(img, np.ndarray)
    out = _resize_spectrum(torch.fft.fft2(torch.as_tensor(img, dtype=torch.float32)), n_new)
    return out.numpy() if is_np else out


def band_limited_mask(masks, n_out=C.N_OUT):
    """Mask spectrum cropped to the 64 x 64 band: lossless input for the surrogates (the lens
    passes nothing above NA(1 + sigma)/lambda = 12.2 cycles per clip)."""
    return fourier_resample(masks, n_out)


def gaussian_filter_ft(n, dx, sigma_nm):
    f = torch.fft.fftfreq(n, d=dx)
    return torch.exp(-2 * np.pi ** 2 * sigma_nm ** 2 * (f[:, None] ** 2 + f[None, :] ** 2))


def resist_latent(aerial, n_up=C.N, blur_nm=C.RESIST_BLUR):
    """Acid-diffused latent image (Gaussian blur of the aerial image) on an n_up x n_up grid.

    Exact: the blurred image is band-limited, so spectral zero-padding interpolates it without error.
    """
    is_np = isinstance(aerial, np.ndarray)
    t = torch.as_tensor(aerial, dtype=torch.float32)
    n = t.shape[-1]
    dx_in = C.N * C.DX / n
    out = _resize_spectrum(torch.fft.fft2(t) * gaussian_filter_ft(n, dx_in, blur_nm), n_up)
    return out.numpy() if is_np else out


def printed(latent, dose=1.0, threshold=None):
    threshold = anchored_threshold() if threshold is None else threshold
    return dose * latent > threshold


# ----------------------------------------------------------------------------------------------
# Gratings, CD measurement and threshold anchoring
# ----------------------------------------------------------------------------------------------
def grating_mask(line_nm, pitch_nm, n=C.N, dx=C.DX):
    """Periodic horizontal line/space grating; line k occupies rows [k*pitch, k*pitch + line)."""
    line_px, pitch_px = int(round(line_nm / dx)), int(round(pitch_nm / dx))
    rows = (np.arange(n) % pitch_px) < line_px
    return np.repeat(rows[:, None], n, axis=1).astype(np.float32)


def cd_1d(profile, center, threshold, h):
    """Width (nm) of the above-threshold run containing index `center` of a periodic 1D profile."""
    p = np.asarray(profile, dtype=np.float64) - threshold
    n = len(p)
    if p[center % n] <= 0:
        return 0.0
    r = center
    while p[(r + 1) % n] > 0:
        r += 1
        if r - center >= n:
            return n * h
    l = center
    while p[(l - 1) % n] > 0:
        l -= 1
    right = r + p[r % n] / (p[r % n] - p[(r + 1) % n])
    left = l - p[l % n] / (p[l % n] - p[(l - 1) % n])
    return (right - left) * h


def grating_cd(line_nm, pitch_nm, focus=0.0, dose=1.0, threshold=None, sim=None, n_up=256):
    """Printed CD (nm) of a periodic grating, measured on the Fourier-interpolated latent image."""
    sim = sim or default_simulator()
    threshold = anchored_threshold() if threshold is None else threshold
    lat = resist_latent(sim.aerial(torch.tensor(grating_mask(line_nm, pitch_nm)), focus), n_up)[0].numpy()
    r = n_up // C.N
    center = int(round(r * (line_nm / C.DX - 1) / 2))
    return cd_1d(dose * lat[:, 0], center, threshold, C.N * C.DX / n_up)


@functools.lru_cache(maxsize=8)
def anchored_threshold(line_nm=C.ANCHOR_LINE, pitch_nm=C.ANCHOR_PITCH, n_src=C.SOURCE_N):
    """Bisect the resist threshold so the anchor grating prints on size at nominal dose and focus."""
    sim = default_simulator(n_src)
    lat = resist_latent(sim.aerial(torch.tensor(grating_mask(line_nm, pitch_nm))), 256)[0].numpy()
    prof = lat[:, 0]
    center = int(round(2 * (line_nm / C.DX - 1) / 2))
    lo, hi = float(prof.min()), float(prof.max())
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if cd_1d(prof, center, mid, 4.0) > line_nm else (lo, mid)
    return 0.5 * (lo + hi)
