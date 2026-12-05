"""Audio loading and preprocessing (Phase 2, Section 2.2).

Pipeline: load -> mono / 16 kHz -> spectral-gating noise reduction ->
silence trimming -> pre-emphasis -> peak normalisation -> fixed length.
"""

from __future__ import annotations

import numpy as np
import librosa
import soundfile as sf


def load_audio(path, sr: int = 16000) -> np.ndarray:
    """Load any audio file as mono float32 at ``sr``."""
    y, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y.astype(np.float32)


def spectral_gate(y: np.ndarray, n_fft: int = 512, hop: int = 128,
                  noise_quantile: float = 0.1, n_std: float = 1.5,
                  prop_decrease: float = 0.8) -> np.ndarray:
    """Stationary spectral gating.

    The noise profile is estimated from the quietest ``noise_quantile`` of
    frames; time-frequency bins below ``mean + n_std * std`` of that profile
    are attenuated by ``prop_decrease``. A small smoothing of the mask avoids
    musical-noise artefacts.
    """
    if len(y) < n_fft:
        return y
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    mag, phase = np.abs(stft), np.angle(stft)
    db = librosa.amplitude_to_db(mag + 1e-10)

    frame_energy = db.mean(axis=0)
    thresh_e = np.quantile(frame_energy, noise_quantile)
    noise_frames = db[:, frame_energy <= thresh_e]
    if noise_frames.shape[1] == 0:
        return y
    noise_thresh = noise_frames.mean(axis=1) + n_std * noise_frames.std(axis=1)

    mask = (db >= noise_thresh[:, None]).astype(np.float32)
    # smooth the mask over time/frequency with a small box filter
    from scipy.ndimage import uniform_filter

    mask = uniform_filter(mask, size=(3, 5))
    gain = 1.0 - prop_decrease * (1.0 - mask)
    out = librosa.istft(mag * gain * np.exp(1j * phase), hop_length=hop, length=len(y))
    return out.astype(np.float32)


def preprocess(y: np.ndarray, sr: int, duration_s: float, pre_emphasis: float = 0.97,
               trim_top_db: float = 30, gating: bool = True) -> np.ndarray:
    if gating:
        y = spectral_gate(y)
    y_trim, _ = librosa.effects.trim(y, top_db=trim_top_db)
    if len(y_trim) > sr * 0.3:  # keep original if trimming removed almost everything
        y = y_trim
    if pre_emphasis:
        y = np.append(y[0], y[1:] - pre_emphasis * y[:-1])
    peak = np.max(np.abs(y)) + 1e-8
    y = 0.95 * y / peak
    return fix_length(y, int(sr * duration_s))


def fix_length(y: np.ndarray, n: int) -> np.ndarray:
    """Centre-crop or zero-pad to exactly ``n`` samples."""
    if len(y) > n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    if len(y) < n:
        pad = n - len(y)
        return np.pad(y, (pad // 2, pad - pad // 2))
    return y
