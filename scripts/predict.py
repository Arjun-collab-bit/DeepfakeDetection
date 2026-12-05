"""Explainable prediction for a single audio file.

  python scripts/predict.py path/to/clip.wav --transcript "Kids are talking by the door"

Without --transcript the text branch uses the configured ASR backend
(``text.asr`` in config.yaml; ``none`` means an empty transcript).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.audio import load_audio, preprocess  # noqa: E402
from audioguard.config import EMOTIONS, get_device, load_config, resolve  # noqa: E402
from audioguard.engine import load_model  # noqa: E402
from audioguard.features import extract_all  # noqa: E402
from audioguard.text import sentiment_vector, transcribe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--transcript", default=None)
    ap.add_argument("--variant", default="fusion")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.train.device)
    run_dir = resolve(cfg.paths.runs_dir) / args.variant
    model, norm, _ = load_model(run_dir / "model.pt", cfg, device)
    metrics_f = run_dir / "metrics.json"
    thr = json.loads(metrics_f.read_text())["threshold_from_val"] if metrics_f.exists() else 0.5

    a = cfg.audio
    y = preprocess(load_audio(args.audio, a.sample_rate), a.sample_rate, a.duration_s,
                   a.pre_emphasis, a.trim_top_db, a.spectral_gating)
    f = extract_all(y, a.sample_rate, cfg.features)
    text = args.transcript if args.transcript is not None else transcribe(args.audio, cfg.text.asr, "")
    sent = sentiment_vector(text, cfg.text.backend)

    mel = torch.tensor((f["logmel"] - norm["mel_mean"]) / norm["mel_std"], dtype=torch.float32)[None]
    pros = torch.tensor((f["prosody"] - norm["pros_mean"]) / norm["pros_std"], dtype=torch.float32)[None]
    with torch.no_grad():
        r = model(mel.to(device), pros.to(device), torch.tensor(sent)[None].to(device))
    p_fake = float(torch.softmax(r["logits"], 1)[0, 1])
    emo_p = torch.softmax(r["emotion_logits"], 1)[0].cpu().numpy()
    inc = r["inconsistency_features"][0].cpu().numpy()
    top = np.argsort(-emo_p)[:3]

    verdict = "DEEPFAKE" if p_fake >= thr else "GENUINE"
    print(f"\nFile        : {args.audio}")
    print(f"Verdict     : {verdict}  (P(fake)={p_fake:.3f}, threshold={thr:.3f})")
    print(f"Transcript  : {text!r}")
    print(f"Text        : sentiment compound={sent[3]:+.3f} (neg={sent[0]:.2f}, neu={sent[1]:.2f}, pos={sent[2]:.2f})")
    print("Voice       : " + ", ".join(f"{EMOTIONS[i]} {emo_p[i]:.2f}" for i in top))
    print(f"Affect      : acoustic valence={inc[0]:+.2f} arousal={inc[1]:+.2f} | text valence={inc[2]:+.2f}")
    print(f"Mismatch    : valence gap={inc[3]:.2f}, emotion entropy={inc[4]:.2f}, "
          f"inconsistency score={float(r['inconsistency'][0]):.3f}")
    w = r["modality_weights"][0].cpu().numpy()
    print(f"Attention   : acoustic={w[0]:.2f} semantic={w[1]:.2f}\n")


if __name__ == "__main__":
    main()
