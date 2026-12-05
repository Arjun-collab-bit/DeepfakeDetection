"""Channel degradations used for augmentation and robustness testing.

The training chains and the test chain are kept different on purpose, so the
robustness test uses codecs the model never saw during training:

* ``augment``    (training, v1+v2): AAC 48 kbit/s + mild band limiting + noise at 25-35 dB SNR
* ``narrowband`` (training, v2):    random narrow band-pass (200-400 Hz to 3000-4000 Hz),
  8 kHz resampling, IMA-ADPCM codec, noise at 10-25 dB SNR
* ``telephone``  (testing only):    300-3400 Hz band-pass, 8 kHz resampling,
  G.711 mu-law quantisation, AAC 24 kbit/s and noise at 15 dB SNR.

The narrowband chain shares the *bandwidth* of a phone line with the test chain,
but neither of its codecs (G.711 mu-law, AAC 24 kbit/s).

AAC encoding uses macOS ``afconvert``; on other systems ``ffmpeg`` is used if
present, otherwise the codec step is skipped (and a warning is printed once).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from .audio import load_audio

_WARNED = False


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p_sig = np.mean(y ** 2) + 1e-12
    p_noise = p_sig / (10 ** (snr_db / 10))
    return (y + rng.normal(0, np.sqrt(p_noise), size=y.shape)).astype(np.float32)


def bandpass(y: np.ndarray, sr: int, lo: float, hi: float, order: int = 6) -> np.ndarray:
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, y).astype(np.float32)


def mu_law(y: np.ndarray, mu: int = 255) -> np.ndarray:
    """8-bit G.711 mu-law companding round trip."""
    y = np.clip(y, -1, 1)
    enc = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
    q = np.round((enc + 1) / 2 * mu) / mu * 2 - 1
    return (np.sign(q) * (1 / mu) * ((1 + mu) ** np.abs(q) - 1)).astype(np.float32)


def aac_roundtrip(y: np.ndarray, sr: int, bitrate: int) -> np.ndarray:
    global _WARNED
    with tempfile.TemporaryDirectory() as td:
        src, enc, dst = Path(td) / "in.wav", Path(td) / "enc.m4a", Path(td) / "out.wav"
        sf.write(src, y, sr, subtype="PCM_16")
        if shutil.which("afconvert"):
            cmds = [["afconvert", "-f", "m4af", "-d", "aac", "-b", str(bitrate), str(src), str(enc)],
                    ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sr}", str(enc), str(dst)]]
        elif shutil.which("ffmpeg"):
            cmds = [["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-c:a", "aac",
                     "-b:a", str(bitrate), str(enc)],
                    ["ffmpeg", "-loglevel", "error", "-y", "-i", str(enc), "-ar", str(sr), str(dst)]]
        else:
            if not _WARNED:
                warnings.warn("No afconvert/ffmpeg found: codec degradation skipped.")
                _WARNED = True
            return y
        for c in cmds:
            subprocess.run(c, check=True, capture_output=True, timeout=60)
        out = load_audio(dst, sr)
    n = len(y)
    return np.pad(out, (0, max(0, n - len(out))))[:n]


def adpcm_roundtrip(y8: np.ndarray, sr8: int = 8000) -> np.ndarray:
    """IMA-ADPCM (4 bit) codec round trip at 8 kHz."""
    global _WARNED
    with tempfile.TemporaryDirectory() as td:
        src, enc, dst = Path(td) / "in.wav", Path(td) / "enc.caf", Path(td) / "out.wav"
        sf.write(src, np.clip(y8, -1, 1), sr8, subtype="PCM_16")
        if shutil.which("afconvert"):
            cmds = [["afconvert", "-f", "caff", "-d", "ima4", str(src), str(enc)],
                    ["afconvert", "-f", "WAVE", "-d", f"LEI16@{sr8}", str(enc), str(dst)]]
        elif shutil.which("ffmpeg"):
            enc = Path(td) / "enc.wav"
            cmds = [["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-c:a", "adpcm_ima_wav", str(enc)],
                    ["ffmpeg", "-loglevel", "error", "-y", "-i", str(enc), str(dst)]]
        else:
            if not _WARNED:
                warnings.warn("No afconvert/ffmpeg found: codec degradation skipped.")
                _WARNED = True
            return y8
        for c in cmds:
            subprocess.run(c, check=True, capture_output=True, timeout=60)
        out = load_audio(dst, sr8)
    n = len(y8)
    return np.pad(out, (0, max(0, n - len(out))))[:n]


def narrowband_chain(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    y = bandpass(y, sr, rng.uniform(200, 400), rng.uniform(3000, 3900))
    y8 = signal.resample_poly(y, 1, sr // 8000)
    y8 = adpcm_roundtrip(0.9 * y8 / (np.max(np.abs(y8)) + 1e-8))
    y = signal.resample_poly(y8, sr // 8000, 1).astype(np.float32)
    return add_noise(y, rng.uniform(10, 25), rng)


def augment_chain(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    y = aac_roundtrip(y, sr, 48000)
    y = bandpass(y, sr, rng.uniform(80, 200), rng.uniform(5500, 7500))
    return add_noise(y, rng.uniform(25, 35), rng)


def telephone_chain(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    y = bandpass(y, sr, 300, 3400)
    y8 = signal.resample_poly(y, 1, sr // 8000)
    y8 = mu_law(y8 / (np.max(np.abs(y8)) + 1e-8))
    y = signal.resample_poly(y8, sr // 8000, 1).astype(np.float32)
    y = aac_roundtrip(y, sr, 24000)
    return add_noise(y, 15.0, rng)


CHAINS = {"augment": augment_chain, "narrowband": narrowband_chain, "telephone": telephone_chain}
