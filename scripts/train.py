"""Train AudioGuard (two-stage) or one of its ablations.

  python scripts/train.py                       # full multimodal model
  python scripts/train.py --variant acoustic    # acoustic-only ablation
  python scripts/train.py --variant semantic    # semantic-only ablation

Outputs go to runs/<variant>/: model.pt, history.json, train_log.txt, loss curves.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.config import get_device, load_config, resolve, set_seed  # noqa: E402
from audioguard.data import AudioGuardDataset, FeatureStore, fit_norm  # noqa: E402
from audioguard.engine import pretrain_emotion, train_fusion  # noqa: E402
from audioguard.models import AudioGuard  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--variant", choices=["fusion", "acoustic", "semantic"], default="fusion")
    ap.add_argument("--epochs", type=int, default=None, help="override stage-2 epochs (smoke tests)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
        cfg["train"]["pretrain_epochs"] = min(cfg["train"]["pretrain_epochs"], args.epochs)
    set_seed(cfg.seed)
    device = get_device(cfg.train.device)
    out_dir = resolve(cfg.paths.runs_dir) / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "train_log.txt", "w")

    def log(msg):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    df = pd.read_csv(resolve(cfg.paths.manifest))
    tr, va = df[df.split == "train"], df[df.split == "val"]
    log(f"device={device} variant={args.variant} train={len(tr)} val={len(va)}")

    tc = cfg.train
    aug_conds = list(tc.get("aug_conditions", ["augment"]))
    val_conds = list(tc.get("val_conditions", ["clean"]))
    s_tr = FeatureStore(tr, cfg, "clean")
    s_tr_aug = [FeatureStore(tr, cfg, c) for c in aug_conds]
    norm = fit_norm(s_tr)
    log(f"training augmentation copies: {aug_conds}; validation pooled over: {val_conds}")

    ds_tr = AudioGuardDataset(s_tr, norm, s_tr_aug, tc.degrade_aug_prob, tc.spec_augment, cfg.seed)
    # validation = clean + degraded copies of the val clips (never the test chain)
    ds_va = ConcatDataset([AudioGuardDataset(FeatureStore(va, cfg, c), norm) for c in val_conds])
    g = torch.Generator().manual_seed(cfg.seed)
    dl_tr = DataLoader(ds_tr, batch_size=tc.batch_size, shuffle=True, generator=g)
    dl_va = DataLoader(ds_va, batch_size=64)
    # stage 1 only needs genuine clips (the only ones with emotion labels)
    genuine_idx = np.flatnonzero(s_tr.labels == 0)
    dl_pre = DataLoader(Subset(ds_tr, genuine_idx), batch_size=tc.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(cfg.seed))

    mc = cfg.model
    model = AudioGuard(cfg.features.n_mels, mc.emb_dim, mc.lstm_hidden, mc.n_emotions, mc.dropout,
                       use_acoustic=args.variant != "semantic",
                       use_semantic=args.variant != "acoustic").to(device)
    log(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    t0 = time.time()
    pre_hist = []
    if args.variant != "semantic":
        pre_hist = pretrain_emotion(model, dl_pre, dl_va, cfg, device, log)
    hist, best = train_fusion(model, dl_tr, dl_va, cfg, device, log,
                              freeze_epochs=3 if args.variant != "semantic" else 0)
    log(f"training time: {time.time() - t0:.1f}s, best val EER={best['eer']:.4f} @ epoch {best['epoch']}")

    torch.save({"state_dict": model.state_dict(), "variant": args.variant,
                "norm": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in norm.items()},
                "config": dict(cfg), "best_epoch": best["epoch"], "best_val_eer": best["eer"]},
               out_dir / "model.pt")
    with open(out_dir / "history.json", "w") as fh:
        json.dump({"pretrain": pre_hist, "fusion": hist, "best_epoch": best["epoch"]}, fh, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = [h["epoch"] for h in hist]
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="train (focal+aux)")
    ax[0].plot(ep, [h["val_bce"] for h in hist], label="validation BCE")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].set_title("Loss")
    ax[1].plot(ep, [100 * h["val_eer"] for h in hist], color="C3")
    ax[1].axvline(best["epoch"], ls="--", color="grey", label=f"best epoch {best['epoch']}")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("EER (%)"); ax[1].legend(); ax[1].set_title("Validation EER")
    fig.suptitle(f"AudioGuard training ({args.variant})")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    log(f"saved {(out_dir / 'model.pt').relative_to(resolve('.'))}")


if __name__ == "__main__":
    main()
