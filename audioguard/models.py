"""Neural networks (Phase 2, Section 4; Phase 3, Section 3.2).

AcousticEmotionNet (AEN)
    log-Mel -> residual CNN -> BiLSTM -> attention pooling  (+ prosody MLP)
    -> 128-d acoustic embedding, emotion logits (8 RAVDESS classes)

SemanticSentimentNet (SSN)
    sentiment vector [neg, neu, pos, compound] -> MLP -> 128-d embedding

AffectiveInconsistency
    maps the emotion distribution to (valence, arousal) on Russell's
    circumplex and compares it with text sentiment -> interpretable
    inconsistency features + a scalar Inconsistency Score.

AudioGuard (fusion)
    modality attention gate over [acoustic, semantic] embeddings, concatenated
    with emotion probabilities and inconsistency features -> MLP -> 2 logits
    (genuine / fake).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EMOTION_VA, EMOTIONS
from .features import PROSODY_NAMES
from .text import TEXT_DIM

N_PROSODY = len(PROSODY_NAMES)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, pool=(2, 2)):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.pool = nn.MaxPool2d(pool)

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        h = self.b2(self.c2(h))
        return self.pool(F.relu(h + self.skip(x)))


class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.w = nn.Linear(dim, 1)

    def forward(self, h):  # h: (B, T, D)
        a = torch.softmax(self.w(h).squeeze(-1), dim=1)
        return (h * a.unsqueeze(-1)).sum(1), a


class AcousticEmotionNet(nn.Module):
    def __init__(self, n_mels=64, emb_dim=128, lstm_hidden=64, n_emotions=8, dropout=0.3):
        super().__init__()
        self.cnn = nn.Sequential(ResBlock(1, 16), ResBlock(16, 32), ResBlock(32, 64, pool=(2, 1)))
        freq_out = n_mels // 8
        self.lstm = nn.LSTM(64 * freq_out, lstm_hidden, batch_first=True, bidirectional=True)
        self.pool = AttentionPool(2 * lstm_hidden)
        self.prosody = nn.Sequential(nn.Linear(N_PROSODY, 32), nn.ReLU())
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * lstm_hidden + 32, emb_dim), nn.ReLU())
        self.emotion_head = nn.Linear(emb_dim, n_emotions)

    def forward(self, logmel, prosody):
        # logmel: (B, n_mels, T)
        x = self.cnn(logmel.unsqueeze(1))              # (B, C, F', T')
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)  # (B, T', C*F')
        h, _ = self.lstm(x)
        pooled, attn = self.pool(h)
        emb = self.proj(torch.cat([pooled, self.prosody(prosody)], dim=1))
        return emb, self.emotion_head(emb), attn


class SemanticSentimentNet(nn.Module):
    def __init__(self, emb_dim=128, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(TEXT_DIM, 64), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(64, emb_dim), nn.ReLU())

    def forward(self, sent):
        return self.net(sent)


class AffectiveInconsistency(nn.Module):
    """Interpretable emotion-vs-sentiment mismatch features.

    Returns (features[B, 5], score[B]) where features are
    [acoustic valence, acoustic arousal, text valence, |valence gap|, emotion entropy]
    and score = |valence gap| scaled by acoustic confidence.
    """

    N_FEATURES = 5

    def __init__(self):
        super().__init__()
        va = torch.tensor([EMOTION_VA[e] for e in EMOTIONS], dtype=torch.float32)
        self.register_buffer("va", va)

    def forward(self, emotion_logits, sent):
        p = torch.softmax(emotion_logits, dim=1)
        val_a, aro_a = (p @ self.va).unbind(1)
        val_t = sent[:, 3]  # compound / pos-neg in [-1, 1]
        gap = (val_a - val_t).abs()
        entropy = -(p * torch.log(p + 1e-8)).sum(1) / torch.log(torch.tensor(float(p.shape[1])))
        score = gap * (1 - entropy)
        feats = torch.stack([val_a, aro_a, val_t, gap, entropy], dim=1)
        return feats, score


class AudioGuard(nn.Module):
    def __init__(self, n_mels=64, emb_dim=128, lstm_hidden=64, n_emotions=8, dropout=0.3,
                 use_acoustic=True, use_semantic=True):
        super().__init__()
        assert use_acoustic or use_semantic
        self.use_acoustic, self.use_semantic = use_acoustic, use_semantic
        self.aen = AcousticEmotionNet(n_mels, emb_dim, lstm_hidden, n_emotions, dropout)
        self.ssn = SemanticSentimentNet(emb_dim, dropout)
        self.incons = AffectiveInconsistency()
        self.gate = nn.Linear(2 * emb_dim, 2)
        extra = n_emotions + AffectiveInconsistency.N_FEATURES
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim + extra, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, logmel, prosody, sent):
        emb_a, emo_logits, attn_t = self.aen(logmel, prosody)
        emb_t = self.ssn(sent)
        if not self.use_acoustic:
            emb_a = torch.zeros_like(emb_a)
            emo_logits = torch.zeros_like(emo_logits)
        if not self.use_semantic:
            emb_t = torch.zeros_like(emb_t)
            sent = torch.zeros_like(sent)
        w = torch.softmax(self.gate(torch.cat([emb_a, emb_t], 1)), dim=1)  # modality attention
        if not self.use_acoustic:
            w = torch.tensor([0.0, 1.0], device=w.device).expand_as(w)
        if not self.use_semantic:
            w = torch.tensor([1.0, 0.0], device=w.device).expand_as(w)
        fused = w[:, :1] * emb_a + w[:, 1:] * emb_t
        inc_feats, inc_score = self.incons(emo_logits, sent)
        z = torch.cat([fused, torch.softmax(emo_logits, 1), inc_feats], dim=1)
        return {
            "logits": self.classifier(z),
            "emotion_logits": emo_logits,
            "emb_a": emb_a,
            "emb_t": emb_t,
            "modality_weights": w,
            "inconsistency": inc_score,
            "inconsistency_features": inc_feats,
            "time_attention": attn_t,
        }
