"""Torch device selection: cuda -> mps -> cpu (only torch backends use this)."""

from __future__ import annotations

import os


def resolve_device(preference: str = "auto") -> str:
    preference = os.environ.get("CHORDSCRIBE_DEVICE", preference) if preference == "auto" \
        else preference
    if preference != "auto":
        return preference
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        # Let unsupported MPS ops fall back to CPU instead of raising.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"
