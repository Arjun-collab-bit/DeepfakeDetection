"""Training / inference loops shared by the scripts."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .losses import FocalLoss, contrastive_alignment
from .metrics import compute_eer


def cosine_warmup(optimizer, total_steps: int, warmup_frac: float):
    warm = max(1, int(total_steps * warmup_frac))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def _to(batch, device):
    return [b.to(device) for b in batch]


def pretrain_emotion(model, loader: DataLoader, val_loader: DataLoader, cfg, device, log=print):
    """Stage 1: train the acoustic emotion network on genuine speech only.

    With ``train.mixup_alpha > 0`` each batch is mixed with a shuffled copy of
    itself (Zhang et al., 2018): inputs are interpolated with weight lambda ~
    Beta(alpha, alpha) and the loss is the same mix of both label losses.
    """
    tc = cfg.train
    alpha = float(tc.get("mixup_alpha", 0.0))
    rng = np.random.default_rng(cfg.seed)
    aen = model.aen
    opt = torch.optim.AdamW(aen.parameters(), lr=tc.lr * 5, weight_decay=tc.weight_decay)
    sched = cosine_warmup(opt, tc.pretrain_epochs * len(loader), tc.warmup_frac)
    history = []
    for ep in range(tc.pretrain_epochs):
        aen.train()
        tot, n = 0.0, 0
        for mel, pros, _, _, emo in loader:
            mel, pros, emo = mel.to(device), pros.to(device), emo.to(device)
            keep = emo >= 0
            if keep.sum() == 0:
                continue
            mel, pros, emo = mel[keep], pros[keep], emo[keep]
            if alpha > 0 and len(emo) > 1:
                lam = float(rng.beta(alpha, alpha))
                perm = torch.randperm(len(emo), device=device)
                mel = lam * mel + (1 - lam) * mel[perm]
                pros = lam * pros + (1 - lam) * pros[perm]
                _, logits, _ = aen(mel, pros)
                loss = lam * F.cross_entropy(logits, emo) + (1 - lam) * F.cross_entropy(logits, emo[perm])
            else:
                _, logits, _ = aen(mel, pros)
                loss = F.cross_entropy(logits, emo)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(emo)
            n += len(emo)
        acc = emotion_accuracy(model, val_loader, device)
        history.append({"epoch": ep + 1, "loss": tot / max(1, n), "val_emotion_acc": acc})
        log(f"[pretrain] epoch {ep + 1:02d} loss={tot / max(1, n):.4f} val_emotion_acc={acc:.3f}")
    return history


@torch.no_grad()
def emotion_accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for mel, pros, _, _, emo in loader:
        mel, pros, emo = mel.to(device), pros.to(device), emo.to(device)
        keep = emo >= 0
        if keep.sum() == 0:
            continue
        _, logits, _ = model.aen(mel[keep], pros[keep])
        correct += (logits.argmax(1) == emo[keep]).sum().item()
        total += keep.sum().item()
    return correct / max(1, total)


@torch.no_grad()
def predict(model, loader, device) -> dict:
    model.eval()
    keys = ["prob_fake", "label", "emotion", "emotion_pred", "inconsistency", "w_acoustic", "w_semantic"]
    out = {k: [] for k in keys}
    out["inconsistency_features"] = []
    for mel, pros, sent, y, emo in loader:
        r = model(mel.to(device), pros.to(device), sent.to(device))
        out["prob_fake"].append(torch.softmax(r["logits"], 1)[:, 1].cpu())
        out["label"].append(y)
        out["emotion"].append(emo)
        out["emotion_pred"].append(r["emotion_logits"].argmax(1).cpu())
        out["inconsistency"].append(r["inconsistency"].cpu())
        out["w_acoustic"].append(r["modality_weights"][:, 0].cpu())
        out["w_semantic"].append(r["modality_weights"][:, 1].cpu())
        out["inconsistency_features"].append(r["inconsistency_features"].cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def train_fusion(model, loader, val_loader, cfg, device, log=print, freeze_epochs: int = 3):
    """Stage 2: multimodal training with focal + emotion + contrastive losses.

    For the first ``freeze_epochs`` the pretrained acoustic backbone is frozen
    (only fusion layers learn); afterwards the whole network is fine-tuned with
    a lower learning rate. Early stopping on validation EER.
    """
    tc = cfg.train
    labels = loader.dataset.s.labels
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weight = torch.tensor(counts.sum() / (2 * counts), device=device)
    focal = FocalLoss(tc.focal_gamma, weight).to(device)

    backbone = list(model.aen.parameters())
    backbone_ids = {id(p) for p in backbone}
    head = [p for p in model.parameters() if id(p) not in backbone_ids]
    opt = torch.optim.AdamW([{"params": head, "lr": tc.lr},
                             {"params": backbone, "lr": 0.0}], weight_decay=tc.weight_decay)
    sched = cosine_warmup(opt, tc.epochs * len(loader), tc.warmup_frac)

    best = {"eer": float("inf"), "state": None, "epoch": 0}
    history, bad = [], 0
    for ep in range(tc.epochs):
        if ep == freeze_epochs:
            log(f"[stage2] unfreezing acoustic backbone (lr={tc.lr_finetune})")
        backbone_lr = 0.0 if ep < freeze_epochs else tc.lr_finetune
        model.train()
        tot, n = 0.0, 0
        for mel, pros, sent, y, emo in loader:
            mel, pros, sent, y, emo = _to((mel, pros, sent, y, emo), device)
            r = model(mel, pros, sent)
            loss = focal(r["logits"], y)
            keep = emo >= 0
            if keep.any() and model.use_acoustic:
                loss = loss + tc.emotion_loss_weight * F.cross_entropy(r["emotion_logits"][keep], emo[keep])
            if tc.contrastive_weight > 0 and model.use_acoustic and model.use_semantic:
                loss = loss + tc.contrastive_weight * contrastive_alignment(r["emb_a"], r["emb_t"], y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            # scheduler resets group lrs, so apply the backbone lr after it
            base = sched.get_last_lr()[0] / tc.lr
            opt.param_groups[1]["lr"] = backbone_lr * base
            tot += loss.item() * len(y)
            n += len(y)

        pv = predict(model, val_loader, device)
        val_eer, _ = compute_eer(pv["label"], pv["prob_fake"])
        val_loss = float(F.binary_cross_entropy(torch.tensor(pv["prob_fake"]).clamp(1e-6, 1 - 1e-6),
                                                torch.tensor(pv["label"]).float()))
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_bce": val_loss, "val_eer": val_eer})
        log(f"[stage2] epoch {ep + 1:02d} train_loss={tot / n:.4f} val_bce={val_loss:.4f} val_eer={val_eer:.4f}")
        if val_eer < best["eer"] - 1e-4 or (best["state"] is None):
            best = {"eer": val_eer, "epoch": ep + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
            if bad >= tc.patience and ep >= freeze_epochs:
                log(f"[stage2] early stopping at epoch {ep + 1} (best epoch {best['epoch']})")
                break
    model.load_state_dict(best["state"])
    return history, best


def load_model(ckpt_path, cfg, device):
    """Rebuild a trained AudioGuard model and its normalisation statistics."""
    from .models import AudioGuard

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = cfg.model
    v = ck["variant"]
    model = AudioGuard(cfg.features.n_mels, mc.emb_dim, mc.lstm_hidden, mc.n_emotions, mc.dropout,
                       use_acoustic=v != "semantic", use_semantic=v != "acoustic")
    model.load_state_dict(ck["state_dict"])
    norm = {k: (np.array(x, dtype=np.float32) if isinstance(x, list) else x) for k, x in ck["norm"].items()}
    return model.to(device).eval(), norm, v
