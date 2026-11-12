"""Physical constants, grids, process window, and paths shared by every module.

Units: lengths in nm, dose relative to nominal (1.0 = anchor dose), intensity relative to clear field.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"            # one folder per stage script, named after it
PREPARE_DIR = RESULTS_DIR / "1_prepare_data"
TRAIN_DIR = RESULTS_DIR / "2_train"
CKPT_DIR = TRAIN_DIR / "checkpoints"
EVAL_DIR = RESULTS_DIR / "3_evaluate"
REPORT_DIR = RESULTS_DIR / "4_report"
DATASET_PATH = DATA_DIR / "dataset.npz"

# --- Optics: ArF water-immersion scanner, conventional partially coherent source -------------
WAVELENGTH = 193.0      # nm
NA = 1.35
N_IMMERSION = 1.44      # water at 193 nm; used for the non-paraxial defocus phase
SIGMA_IN, SIGMA_OUT = 0.0, 0.7
SOURCE_N = 13           # source cells across the diameter -> 149 weighted points (convergence check)

# --- Grids ------------------------------------------------------------------------------------
N = 128                 # mask grid: 128 px x 8 nm = 1.024 um clip (one period of a tiled layout)
DX = 8.0
N_OUT = 64              # aerial grid: 16 nm. Exact, because the image is band-limited to 2NA/lambda
DX_OUT = DX * N / N_OUT
MARGIN_PX = 12          # keep-out band at the clip edge (96 nm) so tiled neighbours stay >= 192 nm apart

# --- Resist (constant-threshold model with Gaussian acid diffusion) ----------------------------
RESIST_BLUR = 10.0      # nm, diffusion length (Gaussian sigma)
ANCHOR_LINE, ANCHOR_PITCH = 48.0, 128.0   # dense grating that prints on size at nominal dose/focus

# --- Process conditions -----------------------------------------------------------------------
FOCUS_LEVELS = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0)   # |defocus| in nm (model is symmetric in +/-z)
FOCUS_MAX = 90.0
DOSE_MIN, DOSE_MAX = 0.90, 1.10                            # range covered by training / demo
PW_DOSES = (0.95, 1.00, 1.05)                              # process-window corners for hotspot labels
PW_FOCUS = (0.0, 30.0, 60.0)
S3_TRAIN_FOCUS_MAX = 45.0                                  # process-extrapolation split

FAMILIES = ("F1 gratings", "F2 line-ends", "F3 contacts", "F4 bends", "F5 random")
SEED = 8803


def ensure_dirs():
    for d in (DATA_DIR, PREPARE_DIR, CKPT_DIR, EVAL_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
