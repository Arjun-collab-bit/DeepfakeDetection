"""Loss functions (Phase 3, Section 4.2)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary/multiclass focal loss (Lin et al., 2017) with optional class weights."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        logp_t = logp.gather(1, target[:, None]).squeeze(1)
        p_t = logp_t.exp()
        loss = -((1 - p_t) ** self.gamma) * logp_t
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


def contrastive_alignment(emb_a, emb_t, labels, margin: float = 0.5):
    """Pull acoustic and semantic embeddings together for genuine clips,
    push them at least ``margin`` apart (in cosine distance) for fakes."""
    d = 1 - F.cosine_similarity(emb_a, emb_t, dim=1)
    genuine = (labels == 0).float()
    return (genuine * d + (1 - genuine) * F.relu(margin - d)).mean()
