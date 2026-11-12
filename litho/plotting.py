"""Plot style and layout/contour helpers shared by the scripts, notebook and demo."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import config as C

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, GREEN, RED, PURPLE, GOLD = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b", "#7a5af8", "#c9a227"
SERIES = [BLUE, ORANGE, GREEN, PURPLE, RED, GOLD, MUTED]
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                                                     "#256abf", "#184f95", "#0d366b"])
MASK_CMAP = LinearSegmentedColormap.from_list("mask", [SURFACE, "#b9b8b1"])
FIELD = C.N * C.DX
EXTENT = [0, FIELD, FIELD, 0]


def style():
    plt.rcParams.update({
        "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURFACE, "figure.facecolor": "white",
        "axes.grid": False, "legend.frameon": False, "savefig.bbox": "tight", "figure.dpi": 110,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def grid_coords(n):
    """Physical coordinates (nm) of the samples of an n x n grid (sample 0 sits at the centre of mask pixel 0)."""
    return (np.arange(n) * (C.N / n) + 0.5) * C.DX


def show_mask(ax, mask, title=None):
    ax.imshow(mask, cmap=MASK_CMAP, extent=EXTENT, vmin=0, vmax=1, interpolation="nearest")
    frame(ax, title)


def show_image(ax, img, title=None, cmap=SEQ, vmin=0, vmax=None, colorbar=None, label=None):
    im = ax.imshow(img, cmap=cmap, extent=EXTENT, vmin=vmin, vmax=vmax, interpolation="bilinear")
    frame(ax, title)
    if colorbar is not None:
        cb = colorbar.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_edgecolor(AXIS)
        cb.ax.tick_params(colors=MUTED, labelsize=7)
        if label:
            cb.set_label(label, color=INK2, fontsize=7)
    return im


def contour(ax, field, level, color, lw=1.4, ls="-"):
    """Draw the iso-line `field == level` of a (Fourier-interpolated) latent image."""
    xy = grid_coords(field.shape[-1])
    if field.min() < level < field.max():
        ax.contour(xy, xy, field, levels=[level], colors=[color], linewidths=lw, linestyles=ls)


def overlay(ax, target, latents, title=None):
    """Target fill + printed contours. latents: list of (latent256, dose, threshold, color, linestyle)."""
    show_mask(ax, target, title)
    for lat, dose, th, color, ls in latents:
        contour(ax, lat, th / dose, color, ls=ls)


def frame(ax, title=None):
    ax.set_xticks([0, FIELD / 2, FIELD])
    ax.set_yticks([0, FIELD / 2, FIELD])
    ax.tick_params(labelsize=7, length=2)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(AXIS)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")


def savefig(fig, path):
    """Save as a 200-dpi PNG (shown in the README and notebook) and close the figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def clean_axes(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
