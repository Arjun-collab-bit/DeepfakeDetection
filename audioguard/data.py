"""Feature caching and PyTorch datasets."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .audio import load_audio, preprocess
from .config import load_config, resolve
from .features import extract_all
from .text import sentiment_vector, transcribe

CONDITIONS = ("clean", "augment", "narrowband", "telephone")


def audio_path(row, condition: str, cfg) -> Path:
    if condition == "clean":
        return resolve(row["path"])
    return resolve(cfg.paths.degraded_dir) / condition / f"{row['id']}.wav"


def _extract(args):
    wav_path, out_path, cfg_path = args
    cfg = load_config(cfg_path)
    a = cfg.audio
    y = load_audio(wav_path, a.sample_rate)
    y = preprocess(y, a.sample_rate, a.duration_s, a.pre_emphasis, a.trim_top_db, a.spectral_gating)
    feats = extract_all(y, a.sample_rate, cfg.features)
    np.savez_compressed(out_path, **feats)
    return out_path


def cache_features(df: pd.DataFrame, cfg, cfg_path=None, workers: int = 4):
    """Extract features for every (clip, condition) pair that has audio."""
    jobs = []
    for _, r in df.iterrows():
        for cond in CONDITIONS:
            src = audio_path(r, cond, cfg)
            if not src.exists():
                continue
            out = resolve(cfg.paths.features_dir) / cond / f"{r['id']}.npz"
            if out.exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((str(src), str(out), cfg_path))
    if not jobs:
        return
    with ProcessPoolExecutor(workers) as ex:
        list(tqdm(ex.map(_extract, jobs, chunksize=8), total=len(jobs), desc="features"))


def text_features(df: pd.DataFrame, cfg) -> np.ndarray:
    out = []
    for _, r in df.iterrows():
        text = transcribe(resolve(r["path"]), cfg.text.asr, fallback=r["transcript"])
        out.append(sentiment_vector(text, cfg.text.backend))
    return np.stack(out)


class FeatureStore:
    """Loads cached features into memory, plus normalisation statistics."""

    def __init__(self, df: pd.DataFrame, cfg, condition: str = "clean"):
        self.df = df.reset_index(drop=True)
        root = resolve(cfg.paths.features_dir) / condition
        self.logmel, self.prosody, self.lfcc = [], [], []
        for rid in self.df["id"]:
            z = np.load(root / f"{rid}.npz")
            self.logmel.append(z["logmel"])
            self.prosody.append(z["prosody"])
            self.lfcc.append(z["lfcc"])
        self.logmel = np.stack(self.logmel)
        self.prosody = np.stack(self.prosody)
        self.text = text_features(self.df, cfg)
        self.labels = self.df["label"].to_numpy()
        self.emotions = self.df["emotion"].to_numpy()


class AudioGuardDataset(Dataset):
    def __init__(self, store: FeatureStore, norm: dict, aug_store=None,
                 aug_prob: float = 0.0, spec_augment: bool = False, seed: int = 0):
        # aug_store: one FeatureStore or a list of them (degraded copies of the same clips)
        if aug_store is not None and not isinstance(aug_store, (list, tuple)):
            aug_store = [aug_store]
        self.s, self.aug, self.norm = store, aug_store or None, norm
        self.aug_prob, self.spec_augment = aug_prob, spec_augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.s.labels)

    def _spec_augment(self, m):
        m = m.copy()
        f, t = m.shape
        for _ in range(2):
            w = self.rng.integers(0, 8)
            f0 = self.rng.integers(0, max(1, f - w))
            m[f0:f0 + w] = 0.0
            w = self.rng.integers(0, 30)
            t0 = self.rng.integers(0, max(1, t - w))
            m[:, t0:t0 + w] = 0.0
        return m

    def __getitem__(self, i):
        src = self.s
        if self.aug is not None and self.rng.random() < self.aug_prob:
            src = self.aug[self.rng.integers(len(self.aug))]
        m = (src.logmel[i] - self.norm["mel_mean"]) / self.norm["mel_std"]
        if self.spec_augment:
            m = self._spec_augment(m)
        p = (src.prosody[i] - self.norm["pros_mean"]) / self.norm["pros_std"]
        return (torch.from_numpy(m.astype(np.float32)), torch.from_numpy(p.astype(np.float32)),
                torch.from_numpy(src.text[i].astype(np.float32)),
                torch.tensor(src.labels[i], dtype=torch.long),
                torch.tensor(src.emotions[i], dtype=torch.long))


def fit_norm(store: FeatureStore) -> dict:
    return {
        "mel_mean": float(store.logmel.mean()),
        "mel_std": float(store.logmel.std() + 1e-6),
        "pros_mean": store.prosody.mean(0),
        "pros_std": store.prosody.std(0) + 1e-6,
    }
