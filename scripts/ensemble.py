"""Score-level ensemble of two trained AudioGuard models (default: v1 + v2 fusion).

v1 (runs_v1/fusion) is strongest on clean audio and v2 (runs/fusion) on the
telephone channel. The ensemble averages their P(fake). The threshold is set
the same way as for single models: the EER point on the pooled validation set
(config ``train.val_conditions``). The test set is never used to choose anything.

  python scripts/ensemble.py
  python scripts/ensemble.py --models runs_v1/fusion runs/fusion --weights 0.5 0.5

Writes runs/ensemble/metrics.json, roc.png, confusion_*.png, predictions_*.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.config import get_device, load_config, resolve  # noqa: E402
from audioguard.data import AudioGuardDataset, FeatureStore  # noqa: E402
from audioguard.engine import load_model, predict  # noqa: E402
from audioguard.metrics import all_metrics, compute_eer  # noqa: E402
from evaluate import plots  # noqa: E402  (same folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", nargs="+", default=["runs_v1/fusion", "runs/fusion"])
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--out", default="runs/ensemble")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.train.device)
    w = np.array(args.weights or [1.0] * len(args.models), dtype=np.float64)
    w = w / w.sum()

    df = pd.read_csv(resolve(cfg.paths.manifest))
    va, te = df[df.split == "val"], df[df.split == "test"]
    val_conds = list(cfg.train.get("val_conditions", ["clean"]))
    splits = {f"val_{c}": (va, c) for c in val_conds}
    splits.update({"test_clean": (te, "clean"), "test_telephone": (te, "telephone")})
    stores = {k: FeatureStore(d, cfg, c) for k, (d, c) in splits.items()}

    probs = {k: [] for k in splits}
    extra = {}
    for m_dir in args.models:
        model, norm, variant = load_model(resolve(m_dir) / "model.pt", cfg, device)
        print(f"scoring with {m_dir} ({variant})")
        for k, store in stores.items():
            p = predict(model, DataLoader(AudioGuardDataset(store, norm), batch_size=64), device)
            probs[k].append(p["prob_fake"])
            extra[k] = p  # labels / emotions are identical across models
        del model

    score = {k: np.tensordot(w, np.stack(v), axes=1) for k, v in probs.items()}
    y_val = np.concatenate([extra[f"val_{c}"]["label"] for c in val_conds])
    s_val = np.concatenate([score[f"val_{c}"] for c in val_conds])
    _, thr = compute_eer(y_val, s_val)

    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"variant": "ensemble", "models": args.models, "weights": w.tolist(),
              "threshold_from_val": thr, "val_conditions": val_conds}
    plot_data = {}
    for cond in ("clean", "telephone"):
        k = f"test_{cond}"
        y, s = extra[k]["label"], score[k]
        m = all_metrics(y, s, thr)
        pred = (s >= thr).astype(int)
        te_r = te.reset_index(drop=True).assign(
            prob_fake=s, pred=pred, **{f"prob_{Path(d).parent.name}": p for d, p in zip(args.models, probs[k])})
        m["accuracy_by_speaker"] = (te_r.assign(ok=te_r.pred == te_r.label)
                                    .groupby("speaker").ok.mean().round(4).to_dict())
        te_r.to_csv(out / f"predictions_{cond}.csv", index=False)
        report[cond] = m
        plot_data[cond] = (y, s, m)
        print(f" ensemble | {cond:9s} | acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
              f"rec={m['recall']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f} eer={100 * m['eer']:.2f}%")
    plots(out, plot_data)
    with open(out / "metrics.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print("threshold", round(thr, 4), "->", out.relative_to(resolve(".")))


if __name__ == "__main__":
    main()
