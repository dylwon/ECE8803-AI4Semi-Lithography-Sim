"""Shared fixtures. Run from the repository root:  python -m pytest

The tests need neither data/dataset.npz nor a GPU; tests that use the committed checkpoints are skipped when
results/2_train/checkpoints is missing.
"""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))

from litho import config as C, data_gen as data, simulator as sim  # noqa: E402

torch.set_num_threads(2)


@pytest.fixture(scope="session")
def sim32():
    """The simulator on the 32 x 32 grid used by the dataset, the surrogates and the demo."""
    return sim.Simulator(n_out=32)


@pytest.fixture(scope="session")
def threshold():
    return sim.anchored_threshold()


@pytest.fixture(scope="session")
def demo_mask():
    return data.demo_layout()


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """A 100-clip dataset (20 per family) built with the real pipeline in a temporary folder."""
    path = tmp_path_factory.mktemp("data") / "dataset.npz"
    data.build_dataset(20, path=path, log=lambda s: None)
    return data.Dataset(path)


def needs_checkpoint(*names):
    missing = [n for n in names if not (C.CKPT_DIR / f"{n}.pt").exists()]
    return pytest.mark.skipif(bool(missing), reason=f"checkpoint(s) not found: {', '.join(missing)}")
