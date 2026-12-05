"""Unpack RAVDESS, build the manifest and the degraded copies.

Steps
1. unzip ``data/raw/ravdess.zip`` (if not yet extracted)
2. build ``data/manifest.csv`` with speaker/generator-independent splits
3. create two degraded copies of every clip:
   * ``augment``   (used as training augmentation)
   * ``telephone`` (used only for the robustness test)

Usage: python scripts/prepare_data.py [--workers 6]
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.audio import load_audio  # noqa: E402
from audioguard.config import EMOTIONS, load_config, resolve  # noqa: E402
from audioguard.degrade import CHAINS  # noqa: E402

STATEMENTS = {1: "Kids are talking by the door", 2: "Dogs are sitting by the door"}


def unzip_ravdess(cfg):
    out = resolve(cfg.paths.ravdess_dir)
    if out.exists() and any(out.rglob("*.wav")):
        return out
    z = resolve(cfg.paths.raw_dir) / "ravdess.zip"
    if not z.exists():
        sys.exit(f"Missing {z}. Run scripts/download_ravdess.sh first.")
    print("Extracting", z)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    return out


def build_manifest(cfg) -> pd.DataFrame:
    rows = []
    sp = cfg.splits
    for p in sorted(resolve(cfg.paths.ravdess_dir).rglob("03-01-*.wav")):
        _, _, emo, inten, stmt, rep, actor = (int(x) for x in p.stem.split("-"))
        split = ("test" if actor in sp.ravdess_test_actors
                 else "val" if actor in sp.ravdess_val_actors else "train")
        rows.append(dict(path=str(p.relative_to(resolve("."))), label=0, source="ravdess",
                         speaker=f"actor{actor:02d}", emotion=emo - 1, intensity=inten,
                         transcript=STATEMENTS[stmt], split=split))

    from generate_tts_fakes import voice_slug, VOICES  # same folder

    slug2voice = {voice_slug(v): v for v in VOICES}
    test_v = {voice_slug(v) for v in sp.tts_test_voices}
    val_v = {voice_slug(v) for v in sp.tts_val_voices}
    for p in sorted(resolve(cfg.paths.tts_dir).glob("tts-*.wav")):
        _, slug, emo, inten, stmt, rep = p.stem.split("-")
        split = "test" if slug in test_v else "val" if slug in val_v else "train"
        rows.append(dict(path=str(p.relative_to(resolve("."))), label=1, source="tts",
                         speaker=slug2voice.get(slug, slug),
                         emotion=-1,  # intended style only, not a true emotion label
                         intensity=int(inten), transcript=STATEMENTS[int(stmt)], split=split,
                         tts_style=EMOTIONS[int(emo) - 1]))
    df = pd.DataFrame(rows)
    df["id"] = [Path(p).stem for p in df.path]
    return df


def degrade_one(args):
    path, cond, out_path, sr, seed = args
    if out_path.exists():
        return
    rng = np.random.default_rng(seed)
    y = load_audio(resolve(path), sr)
    y = CHAINS[cond](y, sr, rng)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, np.clip(y, -1, 1), sr, subtype="PCM_16")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config(args.config)

    unzip_ravdess(cfg)
    df = build_manifest(cfg)
    if (df.label == 1).sum() == 0:
        sys.exit("No TTS fakes found. Run scripts/generate_tts_fakes.py first.")
    man = resolve(cfg.paths.manifest)
    man.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(man, index=False)
    print(df.groupby(["split", "label"]).size().unstack().rename(columns={0: "genuine", 1: "fake"}))

    sr = cfg.audio.sample_rate
    deg_root = resolve(cfg.paths.degraded_dir)
    jobs = []
    for i, r in enumerate(df.itertuples()):
        conds = ["telephone"] if r.split == "test" else list(cfg.train.aug_conditions)
        for c in conds:
            jobs.append((r.path, c, deg_root / c / f"{r.id}.wav", sr, cfg.seed * 100000 + i))
    with ThreadPoolExecutor(args.workers) as ex:
        list(tqdm(ex.map(degrade_one, jobs), total=len(jobs), desc="degrading"))
    print("Manifest:", man)


if __name__ == "__main__":
    main()
