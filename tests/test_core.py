"""Unit tests: metrics, preprocessing, features and model shapes.

Run with:  python -m pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audioguard.audio import fix_length, preprocess, spectral_gate  # noqa: E402
from audioguard.config import load_config  # noqa: E402
from audioguard.degrade import mu_law, narrowband_chain, telephone_chain  # noqa: E402
from audioguard.features import PROSODY_NAMES, extract_all  # noqa: E402
from audioguard.losses import FocalLoss, contrastive_alignment  # noqa: E402
from audioguard.metrics import all_metrics, compute_eer  # noqa: E402
from audioguard.models import AudioGuard  # noqa: E402
from audioguard.text import sentiment_vector  # noqa: E402

CFG = load_config()
SR = CFG.audio.sample_rate


def tone(seconds=2.0, f=220.0):
    t = np.arange(int(SR * seconds)) / SR
    return (0.5 * np.sin(2 * np.pi * f * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_eer_perfect_and_random():
    y = np.array([0] * 50 + [1] * 50)
    assert compute_eer(y, np.r_[np.zeros(50), np.ones(50)])[0] == 0.0
    rng = np.random.default_rng(0)
    eer, _ = compute_eer(np.r_[y, y, y, y], rng.random(400))
    assert 0.35 < eer < 0.65


def test_all_metrics_confusion():
    m = all_metrics([0, 0, 1, 1], [0.1, 0.8, 0.9, 0.2], 0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5


def test_fix_length():
    assert len(fix_length(np.ones(10), 20)) == 20
    assert len(fix_length(np.ones(30), 20)) == 20


def test_spectral_gate_reduces_noise():
    rng = np.random.default_rng(0)
    clean = np.r_[np.zeros(SR), tone(1.0)]
    noisy = clean + 0.02 * rng.standard_normal(len(clean)).astype(np.float32)
    out = spectral_gate(noisy)
    assert np.std(out[: SR // 2]) < np.std(noisy[: SR // 2])


def test_features_shapes():
    y = preprocess(tone(), SR, CFG.audio.duration_s)
    assert len(y) == int(SR * CFG.audio.duration_s)
    f = extract_all(y, SR, CFG.features)
    assert f["logmel"].shape[0] == CFG.features.n_mels
    assert f["mfcc"].shape[0] == 3 * CFG.features.n_mfcc
    assert f["prosody"].shape == (len(PROSODY_NAMES),)
    assert np.isfinite(f["prosody"]).all()


def test_degradation_chain_keeps_length():
    y = tone()
    for chain in (telephone_chain, narrowband_chain):
        out = chain(y, SR, np.random.default_rng(0))
        assert out.shape == y.shape and np.isfinite(out).all()
    assert np.abs(mu_law(np.array([0.5], dtype=np.float32)) - 0.5).max() < 0.02


def test_sentiment_vector():
    pos, neg = sentiment_vector("I love this, it is wonderful"), sentiment_vector("I hate this, it is awful")
    assert pos[3] > 0.3 and neg[3] < -0.3


def test_model_forward_and_losses():
    for ua, us in [(True, True), (True, False), (False, True)]:
        m = AudioGuard(n_mels=64, use_acoustic=ua, use_semantic=us)
        out = m(torch.randn(4, 64, 301), torch.randn(4, len(PROSODY_NAMES)), torch.randn(4, 4))
        assert out["logits"].shape == (4, 2)
        assert out["emotion_logits"].shape == (4, 8)
        assert torch.allclose(out["modality_weights"].sum(1), torch.ones(4))
    y = torch.tensor([0, 1, 0, 1])
    assert FocalLoss()(out["logits"], y).item() > 0
    assert contrastive_alignment(out["emb_a"], out["emb_t"], y).item() >= 0
