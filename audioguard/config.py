"""Configuration loading and small shared helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


class Cfg(dict):
    """Dict with attribute access (nested)."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Cfg(value) if isinstance(value, dict) else value


def load_config(path: str | os.PathLike | None = None) -> Cfg:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return Cfg(yaml.safe_load(fh))


def resolve(p: str | os.PathLike) -> Path:
    """Resolve a config path relative to the repository root."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def get_device(name: str = "auto"):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Apple MPS is opt-in (device: mps): with torch 2.15 the BiLSTM backward
    # pass crashes on MPS, and this model trains quickly on CPU anyway.
    return torch.device("cpu")


# RAVDESS emotion codes (filename field 3) -> names, in index order 0..7
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]

# Russell circumplex coordinates (valence, arousal) in [-1, 1] for each emotion.
# Used to turn the acoustic emotion distribution into continuous affect values
# that can be compared with text sentiment (the "inconsistency score").
EMOTION_VA = {
    "neutral": (0.0, 0.0),
    "calm": (0.3, -0.5),
    "happy": (0.8, 0.5),
    "sad": (-0.7, -0.4),
    "angry": (-0.6, 0.8),
    "fearful": (-0.7, 0.6),
    "disgust": (-0.6, 0.3),
    "surprised": (0.3, 0.8),
}
