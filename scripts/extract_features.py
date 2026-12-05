"""Cache acoustic features for all clips and conditions (clean / augment / telephone).

Usage: python scripts/extract_features.py [--workers 4]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.config import load_config, resolve  # noqa: E402
from audioguard.data import cache_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    df = pd.read_csv(resolve(cfg.paths.manifest))
    cache_features(df, cfg, args.config, args.workers)
    print("features cached in", resolve(cfg.paths.features_dir))


if __name__ == "__main__":
    main()
