"""Load EfficientViT-SAM models from the pinned third_party/efficientvit checkout."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
EVIT_ROOT = REPO_ROOT / "third_party" / "efficientvit"
if str(EVIT_ROOT) not in sys.path:
    sys.path.insert(0, str(EVIT_ROOT))


def _allow_missing_triton() -> None:
    """Let efficientvit import on machines without the `triton` package, which is every Mac.

    efficientvit imports triton (a GPU kernel compiler published for Linux only) at import time,
    for a normalization layer that EfficientViT-SAM never uses. Without it, every script that
    loads the model stops with "No module named 'triton'". If triton is missing, register a
    stand-in that satisfies that import. If triton is installed, nothing changes.
    """
    try:
        import triton  # noqa: F401
    except ImportError:
        import types

        # Let PyTorch finish its own check for triton BEFORE the stand-in exists. Newer PyTorch
        # (e.g. on Colab's CPU runtime) reads triton.language.dtype while torch._dynamo loads,
        # and fails with "module 'triton.language' has no attribute 'dtype'" if it finds the stand-in.
        import torch._dynamo  # noqa: F401
        import torchvision  # noqa: F401

        triton = types.ModuleType("triton")
        triton.jit = lambda fn: fn  # `@triton.jit` then leaves the kernel as plain, never-called Python
        triton.language = types.ModuleType("triton.language")
        triton.language.constexpr = int  # only used as a type hint
        sys.modules["triton"] = triton
        sys.modules["triton.language"] = triton.language


_allow_missing_triton()

from efficientvit.models.efficientvit.sam import EfficientViTSam, EfficientViTSamPredictor  # noqa: E402
from efficientvit.sam_model_zoo import create_efficientvit_sam_model  # noqa: E402

DEFAULT_WEIGHTS = REPO_ROOT / "assets" / "checkpoints" / "efficientvit_sam_l0.pt"


def load_sam(
    name: str = "efficientvit-sam-l0",
    weights: str | os.PathLike | None = None,
    device: str = "cpu",
) -> EfficientViTSam:
    weights = Path(weights) if weights else DEFAULT_WEIGHTS
    if not weights.exists():
        raise FileNotFoundError(f"{weights} not found. Run scripts/setup_assets.sh first.")
    model = create_efficientvit_sam_model(name, pretrained=True, weight_url=str(weights))
    return model.to(device).eval()


def load_predictor(**kwargs) -> EfficientViTSamPredictor:
    return EfficientViTSamPredictor(load_sam(**kwargs))


__all__ = ["load_sam", "load_predictor", "EfficientViTSam", "EfficientViTSamPredictor", "torch"]
