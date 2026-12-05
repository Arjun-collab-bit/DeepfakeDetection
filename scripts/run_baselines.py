"""Classical acoustic baseline: LFCC-GMM (ASVspoof 2019/2021 official baseline style).

Two diagonal GMMs (genuine / fake) are fitted on frame-level LFCC+deltas of
the clean training set. A clip's score is the average log-likelihood ratio
log p(x|fake) - log p(x|genuine); higher = more likely fake.

  python scripts/run_baselines.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.config import load_config, resolve, set_seed  # noqa: E402
from audioguard.metrics import all_metrics, compute_eer  # noqa: E402


def load_lfcc(df, cfg, cond):
    root = resolve(cfg.paths.features_dir) / cond
    out = []
    for i in df["id"]:
        x = np.load(root / f"{i}.npz")["lfcc"].T.astype(np.float64)  # (T, D)
        # drop the zero-padded / silent frames (they are identical and collapse the GMM)
        e = x[:, 0]
        keep = e > np.percentile(e, 20)
        out.append(x[keep] if keep.sum() > 10 else x)
    return out


def score(gm_g, gm_f, clips):
    return np.array([gm_f.score(x) - gm_g.score(x) for x in clips])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--components", type=int, default=64)
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    df = pd.read_csv(resolve(cfg.paths.manifest))
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))

    x_tr = load_lfcc(tr, cfg, "clean")
    rng = np.random.default_rng(cfg.seed)
    frames = {}
    for lab in (0, 1):
        f = np.concatenate([x for x, y in zip(x_tr, tr.label) if y == lab])
        frames[lab] = f[rng.choice(len(f), min(len(f), 150_000), replace=False)]
    mu, sd = np.concatenate(list(frames.values())).mean(0), np.concatenate(list(frames.values())).std(0) + 1e-6
    gms = {}
    for lab in (0, 1):
        gms[lab] = GaussianMixture(args.components, covariance_type="diag", max_iter=100, reg_covar=1e-3,
                                   random_state=cfg.seed).fit((frames[lab] - mu) / sd)
        print(f"GMM class {lab} fitted")

    def run(split_df, cond):
        clips = [(x - mu) / sd for x in load_lfcc(split_df, cfg, cond)]
        s = score(gms[0], gms[1], clips)
        return 1 / (1 + np.exp(-s))  # squash LLR to (0, 1) for thresholding

    # same threshold rule as AudioGuard: EER point on the pooled validation set
    val_conds = list(cfg.train.get("val_conditions", ["clean"]))
    s_va = np.concatenate([run(va, c) for c in val_conds])
    _, thr = compute_eer(np.tile(va.label.to_numpy(), len(val_conds)), s_va)
    report = {"variant": "lfcc_gmm", "threshold_from_val": thr, "val_conditions": val_conds}
    for cond in ("clean", "telephone"):
        m = all_metrics(te.label, run(te, cond), thr)
        report[cond] = m
        print(f" lfcc_gmm | {cond:9s} | acc={m['accuracy']:.4f} f1={m['f1']:.4f} "
              f"auc={m['roc_auc']:.4f} eer={100 * m['eer']:.2f}%")
    out = resolve(cfg.paths.runs_dir) / "lfcc_gmm"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
