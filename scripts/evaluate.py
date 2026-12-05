"""Evaluate trained models on the held-out test set (clean + telephone-degraded).

The decision threshold is fixed on the *validation* set (its EER threshold),
then applied unchanged to the test conditions.

  python scripts/evaluate.py                 # evaluates every runs/<variant>/model.pt
  python scripts/evaluate.py --variant fusion

Writes runs/<variant>/metrics.json, confusion matrices, ROC curves and
per-sample predictions (predictions_<condition>.csv).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.config import EMOTIONS, get_device, load_config, resolve  # noqa: E402
from audioguard.data import AudioGuardDataset, FeatureStore  # noqa: E402
from audioguard.engine import load_model, predict  # noqa: E402
from audioguard.metrics import all_metrics, compute_eer  # noqa: E402



def plots(out_dir, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for cond, (y, s, m) in results.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{cond} (AUC={m['roc_auc']:.3f}, EER={100 * m['eer']:.2f}%)")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(fontsize=8)
    ax.set_title("ROC (positive = deepfake)")
    fig.tight_layout(); fig.savefig(out_dir / "roc.png", dpi=150); plt.close(fig)

    for cond, (_, _, m) in results.items():
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["genuine", "deepfake"]); ax.set_yticks([0, 1], ["genuine", "deepfake"])
        ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.set_title(f"Confusion ({cond})")
        fig.tight_layout(); fig.savefig(out_dir / f"confusion_{cond}.png", dpi=150); plt.close(fig)


def evaluate_variant(run_dir: Path, cfg, device):
    model, norm, variant = load_model(run_dir / "model.pt", cfg, device)
    df = pd.read_csv(resolve(cfg.paths.manifest))
    va, te = df[df.split == "val"], df[df.split == "test"]

    # threshold: EER point on the pooled validation set (clean + training-style degraded copies)
    val_conds = list(cfg.train.get("val_conditions", ["clean"]))
    ds_va = ConcatDataset([AudioGuardDataset(FeatureStore(va, cfg, c), norm) for c in val_conds])
    pv = predict(model, DataLoader(ds_va, batch_size=64), device)
    _, thr = compute_eer(pv["label"], pv["prob_fake"])

    report, plot_data = {"variant": variant, "threshold_from_val": thr, "val_conditions": val_conds}, {}
    for cond in ("clean", "telephone"):
        store = FeatureStore(te, cfg, cond)
        p = predict(model, DataLoader(AudioGuardDataset(store, norm), batch_size=64), device)
        m = all_metrics(p["label"], p["prob_fake"], thr)
        g = p["emotion"] >= 0
        if variant != "semantic":
            m["emotion_acc_genuine"] = float((p["emotion_pred"][g] == p["emotion"][g]).mean())
        m["mean_inconsistency_genuine"] = float(p["inconsistency"][p["label"] == 0].mean())
        m["mean_inconsistency_fake"] = float(p["inconsistency"][p["label"] == 1].mean())
        m["mean_weight_acoustic"] = float(p["w_acoustic"].mean())
        m["mean_weight_semantic"] = float(p["w_semantic"].mean())
        # per-source breakdown (which TTS voice / actor is hardest)
        te_r = te.reset_index(drop=True)
        pred = (p["prob_fake"] >= thr).astype(int)
        te_r = te_r.assign(prob_fake=p["prob_fake"], pred=pred,
                           emotion_pred=[EMOTIONS[i] for i in p["emotion_pred"]],
                           inconsistency=p["inconsistency"],
                           w_acoustic=p["w_acoustic"], w_semantic=p["w_semantic"])
        m["accuracy_by_speaker"] = (te_r.assign(ok=te_r.pred == te_r.label)
                                    .groupby("speaker").ok.mean().round(4).to_dict())
        te_r.to_csv(run_dir / f"predictions_{cond}.csv", index=False)
        report[cond] = m
        plot_data[cond] = (p["label"], p["prob_fake"], m)
    plots(run_dir, plot_data)
    with open(run_dir / "metrics.json", "w") as fh:
        json.dump(report, fh, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg.train.device)
    runs = resolve(cfg.paths.runs_dir)
    variants = [args.variant] if args.variant else [d.name for d in sorted(runs.iterdir())
                                                    if (d / "model.pt").exists()]
    for v in variants:
        r = evaluate_variant(runs / v, cfg, device)
        for cond in ("clean", "telephone"):
            m = r[cond]
            print(f"{v:>9s} | {cond:9s} | acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
                  f"rec={m['recall']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f} eer={100 * m['eer']:.2f}%")


if __name__ == "__main__":
    main()
