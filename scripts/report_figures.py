"""Figures for the research report (reads runs/ and runs_v1/ metrics only).

  python scripts/report_figures.py [--out ../report/figures]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.config import resolve  # noqa: E402

MODELS = [("LFCC-GMM\nbaseline", "runs/lfcc_gmm"), ("AudioGuard v1\nfusion", "runs_v1/fusion"),
          ("AudioGuard v2\nfusion", "runs/fusion"), ("AudioGuard\nensemble", "runs/ensemble")]


def load(p):
    return json.loads((resolve(p) / "metrics.json").read_text())


def bars(out):
    data = {name: load(p) for name, p in MODELS}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(MODELS))
    for ax, key, label in [(axes[0], "accuracy", "Accuracy (%)  higher is better"),
                           (axes[1], "eer", "EER (%)  lower is better")]:
        for k, (cond, col) in enumerate([("clean", "#4C72B0"), ("telephone", "#DD8452")]):
            vals = [100 * data[n][cond][key] for n, _ in MODELS]
            b = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, color=col, label=cond)
            ax.bar_label(b, fmt="%.1f" if key == "accuracy" else "%.2f", fontsize=7, padding=2)
        ax.set_xticks(x, [n for n, _ in MODELS], fontsize=8)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 122)
    axes[0].legend(title="test condition", fontsize=8, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "results_comparison.png", dpi=200)
    plt.close(fig)


def emotion_confusion(out):
    import pandas as pd

    from audioguard.config import EMOTIONS

    df = pd.read_csv(resolve("runs/fusion/predictions_clean.csv"))
    g = df[df.label == 0]
    cm = pd.crosstab(pd.Categorical(g.emotion.map(lambda i: EMOTIONS[i]), EMOTIONS),
                     pd.Categorical(g.emotion_pred, EMOTIONS), normalize="index", dropna=False)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(cm.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if v > 0.5 else "black")
    ax.set_xticks(range(8), EMOTIONS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(8), EMOTIONS, fontsize=8)
    ax.set_xlabel("predicted emotion"); ax.set_ylabel("actual emotion")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "emotion_confusion.png", dpi=200)
    plt.close(fig)


def inconsistency(out):
    """Box plot of the v2 inconsistency score, genuine vs fake, per test condition."""
    import pandas as pd

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    cols = {"genuine": "#4C72B0", "fake": "#DD8452"}
    pos, data, colors, ticks = [], [], [], []
    for c, cond in enumerate(["clean", "telephone"]):
        df = pd.read_csv(resolve(f"runs/fusion/predictions_{cond}.csv"))
        for k, (name, lab) in enumerate([("genuine", 0), ("fake", 1)]):
            pos.append(c * 3 + k)
            data.append(df[df.label == lab].inconsistency.values)
            colors.append(cols[name])
        ticks.append(c * 3 + 0.5)
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True,
                    medianprops=dict(color="black", linewidth=1.5),
                    flierprops=dict(marker="o", markersize=3, alpha=0.4))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col); patch.set_edgecolor("white"); patch.set_linewidth(1.5)
    for p_, d in zip(pos, data):
        ax.text(p_, d.max() + 0.02, f"mean {d.mean():.3f}", ha="center", fontsize=7)
    ax.set_xticks(ticks, ["clean", "telephone"])
    ax.set_xlabel("test condition")
    ax.set_ylabel("inconsistency score")
    ax.set_ylim(0, 0.62)
    ax.yaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=cols["genuine"]), Patch(color=cols["fake"])], ["genuine", "fake"],
              fontsize=8, frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "inconsistency_scores.png", dpi=200)
    plt.close(fig)


def per_speaker(out):
    """Per-speaker accuracy of v1, v2 and the ensemble (from the ensemble predictions)."""
    import pandas as pd

    t1 = load("runs_v1/fusion")["threshold_from_val"]
    t2 = load("runs/fusion")["threshold_from_val"]
    rows = []
    for cond in ["clean", "telephone"]:
        e = pd.read_csv(resolve(f"runs/ensemble/predictions_{cond}.csv"))
        e["v1"] = (e.prob_runs_v1 >= t1).astype(int)
        e["v2"] = (e.prob_runs >= t2).astype(int)
        for spk, d in e.groupby("speaker"):
            rows.append({"condition": cond, "speaker": spk, "n": len(d),
                         **{m: round(100 * (d[c] == d.label).mean(), 1)
                            for m, c in [("v1", "v1"), ("v2", "v2"), ("ensemble", "pred")]}})
    pd.DataFrame(rows).to_csv(out / "per_speaker_accuracy.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../report/figures")
    out = resolve(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    bars(out)
    emotion_confusion(out)
    inconsistency(out)
    per_speaker(out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
