"""Compute device selection: NVIDIA GPU (CUDA), Apple-silicon GPU (MPS) or CPU."""
from __future__ import annotations

import torch


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def use_amp(device: str) -> bool:
    """fp16 autocast only on CUDA. On MPS it was not faster than fp32 (Apple M2, batch 8, 256 px crops:
    0.49 vs 0.45 s per step), so the Apple GPU trains in full precision."""
    return device == "cuda"
