"""Generate the synthetic (deepfake) half of the parallel dataset with macOS TTS.

Following the Phase 2 "data alignment strategy", every TTS voice reads the
*same two sentences* that the RAVDESS actors read, while trying to imitate the
eight RAVDESS emotions at two intensities. Emotion is imitated the way a TTS
user would do it: speaking rate, pitch base / pitch modulation commands and
punctuation. This keeps the text identical between the genuine and fake
classes, so the classifier cannot cheat by reading the words.

Usage:  python scripts/generate_tts_fakes.py [--voices-per-run N] [--workers 6]
Requires macOS (``say``).
"""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.config import EMOTIONS, load_config, resolve  # noqa: E402

VOICES = [
    "Daniel", "Karen", "Moira", "Rishi", "Samantha", "Tessa",
    "Fred", "Kathy", "Ralph", "Junior",
    "Eddy (English (UK))", "Eddy (English (US))", "Flo (English (UK))", "Flo (English (US))",
    "Grandma (English (UK))", "Grandma (English (US))", "Grandpa (English (UK))",
    "Grandpa (English (US))", "Reed (English (UK))", "Reed (English (US))",
    "Rocko (English (UK))", "Rocko (English (US))", "Sandy (English (UK))",
    "Sandy (English (US))", "Shelley (English (UK))", "Shelley (English (US))",
]

STATEMENTS = {1: "Kids are talking by the door", 2: "Dogs are sitting by the door"}

# emotion -> (rate wpm, pitch-base offset, pitch modulation, punctuation)
STYLE = {
    "neutral":   (175, 0, 35, "."),
    "calm":      (150, -3, 20, "."),
    "happy":     (200, 6, 70, "!"),
    "sad":       (130, -6, 15, "..."),
    "angry":     (215, 3, 60, "!"),
    "fearful":   (205, 8, 55, "?!"),
    "disgust":   (155, -3, 40, "."),
    "surprised": (190, 10, 80, "?!"),
}


def voice_slug(v: str) -> str:
    return v.replace(" (English (", "_").replace("))", "").replace(" ", "")


def make_job(voice, stmt, emo, intensity, rep, rng):
    rate, pb, pm, punct = STYLE[emo]
    scale = 1.0 if intensity == 1 else 1.6
    rate = int(175 + (rate - 175) * scale + rng.randint(-10, 10))
    pbas = int(50 + pb * scale + rng.randint(-2, 2))
    pmod = int(min(100, pm * scale + rng.randint(-5, 5)))
    text = f"[[pbas {pbas}]][[pmod {pmod}]]{STATEMENTS[stmt]}{punct}"
    name = f"tts-{voice_slug(voice)}-{EMOTIONS.index(emo) + 1:02d}-{intensity:02d}-{stmt:02d}-{rep:02d}.wav"
    return voice, rate, text, name


def run(job, out_dir: Path):
    voice, rate, text, name = job
    out = out_dir / name
    if out.exists() and out.stat().st_size > 1000:
        return
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(out),
                    "--data-format=LEI16@16000", text], check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if not shutil.which("say"):
        sys.exit("This script needs macOS `say`. Put pre-generated fakes in data/raw/tts_fake instead.")

    cfg = load_config(args.config)
    out_dir = resolve(cfg.paths.tts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    installed = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    voices = [v for v in VOICES if v + " " in installed or v + "\t" in installed]
    missing = sorted(set(VOICES) - set(voices))
    if missing:
        print("Voices not installed, skipped:", ", ".join(missing))

    rng = random.Random(cfg.seed)
    jobs = [make_job(v, s, e, i, r, rng)
            for v in voices for s in STATEMENTS for e in EMOTIONS for i in (1, 2) for r in (1, 2)]
    print(f"Generating {len(jobs)} TTS clips with {len(voices)} voices -> {out_dir}")
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(lambda j: run(j, out_dir), jobs))
    print("done:", len(list(out_dir.glob("*.wav"))), "files")


if __name__ == "__main__":
    main()
