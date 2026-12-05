"""Feature extraction (Phase 2, Section 3).

* log-Mel spectrogram            -> CNN-BiLSTM acoustic branch
* 40 MFCC + delta + delta-delta  -> (frame-level, cached for analysis)
* LFCC                           -> LFCC-GMM baseline
* prosody: F0 (YIN), RMS, ZCR    -> utterance-level prosody statistics
"""

from __future__ import annotations

import numpy as np
import librosa
from scipy.fft import dct


def log_mel(y, sr, fc) -> np.ndarray:
    m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=fc.n_fft, hop_length=fc.hop_length,
                                       win_length=fc.win_length, n_mels=fc.n_mels,
                                       fmin=fc.fmin, fmax=fc.fmax, power=2.0)
    return librosa.power_to_db(m + 1e-10, ref=1.0, top_db=80.0).astype(np.float32)


def mfcc_deltas(y, sr, fc) -> np.ndarray:
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=fc.n_mfcc, n_fft=fc.n_fft,
                             hop_length=fc.hop_length, win_length=fc.win_length, n_mels=fc.n_mels)
    return np.concatenate([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)]).astype(np.float32)


def lfcc(y, sr, fc, n_filters: int = 40) -> np.ndarray:
    """Linear-frequency cepstral coefficients with deltas (ASVspoof baseline feature)."""
    spec = np.abs(librosa.stft(y, n_fft=fc.n_fft, hop_length=fc.hop_length,
                               win_length=fc.win_length)) ** 2
    n_bins = spec.shape[0]
    edges = np.linspace(0, n_bins - 1, n_filters + 2)
    fb = np.zeros((n_filters, n_bins), dtype=np.float32)
    bins = np.arange(n_bins)
    for i in range(n_filters):
        l, c, r = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.clip(np.minimum((bins - l) / (c - l), (r - bins) / (r - c)), 0, None)
    energies = np.log(fb @ spec + 1e-10)
    c = dct(energies, type=2, axis=0, norm="ortho")[: fc.n_lfcc]
    return np.concatenate([c, librosa.feature.delta(c), librosa.feature.delta(c, order=2)]).astype(np.float32)


PROSODY_NAMES = [
    "f0_mean", "f0_std", "f0_range", "f0_slope", "voiced_ratio",
    "rms_mean", "rms_std", "rms_max", "zcr_mean", "zcr_std",
    "onset_rate", "pause_ratio",
]


def prosody(y, sr, fc) -> np.ndarray:
    """Utterance-level prosodic statistics (12 values)."""
    f0 = librosa.yin(y, fmin=fc.f0_min, fmax=fc.f0_max, sr=sr,
                     frame_length=1024, hop_length=fc.hop_length)
    rms = librosa.feature.rms(y=y, frame_length=fc.win_length, hop_length=fc.hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=fc.win_length, hop_length=fc.hop_length)[0]
    n = min(len(f0), len(rms))
    f0, rms_a = f0[:n], rms[:n]
    voiced = (rms_a > 0.1 * rms_a.max()) & (f0 < fc.f0_max * 0.98)
    fv = f0[voiced]
    if len(fv) >= 3:
        semis = 12 * np.log2(fv / 100.0)  # semitones re 100 Hz
        f0_mean, f0_std = float(semis.mean()), float(semis.std())
        f0_range = float(np.percentile(semis, 95) - np.percentile(semis, 5))
        f0_slope = float(np.polyfit(np.arange(len(semis)), semis, 1)[0] * 100)
    else:
        f0_mean = f0_std = f0_range = f0_slope = 0.0
    onsets = librosa.onset.onset_detect(y=y, sr=sr, hop_length=fc.hop_length)
    dur = len(y) / sr
    speech = rms_a > 0.05 * rms_a.max()
    return np.array([
        f0_mean, f0_std, f0_range, f0_slope, float(voiced.mean()),
        float(rms.mean()), float(rms.std()), float(rms.max()),
        float(zcr.mean()), float(zcr.std()),
        len(onsets) / dur, float(1 - speech.mean()),
    ], dtype=np.float32)


def extract_all(y, sr, fc) -> dict:
    return {
        "logmel": log_mel(y, sr, fc),
        "mfcc": mfcc_deltas(y, sr, fc),
        "lfcc": lfcc(y, sr, fc),
        "prosody": prosody(y, sr, fc),
    }
