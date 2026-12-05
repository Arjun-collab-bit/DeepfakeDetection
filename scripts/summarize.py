"""Collect every runs/*/metrics.json into one results table (Markdown + CSV).

  python scripts/summarize.py  ->  runs/results.md, runs/results.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audioguard.config import load_config, resolve  # noqa: E402

NAMES = {"lfcc_gmm": "LFCC-GMM (acoustic baseline)", "acoustic": "AudioGuard acoustic-only",
         "semantic": "AudioGuard semantic-only", "fusion": "AudioGuard multimodal fusion",
         "ensemble": "AudioGuard ensemble (v1+v2 fusion)"}


def main():
    cfg = load_config()
    runs = resolve(cfg.paths.runs_dir)
    rows = []
    for key in NAMES:
        f = runs / key / "metrics.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        for cond in ("clean", "telephone"):
            m = r[cond]
            rows.append({"model": NAMES[key], "condition": cond,
                         "accuracy_%": round(100 * m["accuracy"], 2),
                         "precision_%": round(100 * m["precision"], 2),
                         "recall_%": round(100 * m["recall"], 2),
                         "f1": round(m["f1"], 4), "roc_auc": round(m["roc_auc"], 4),
                         "eer_%": round(100 * m["eer"], 2),
                         "TN": m["tn"], "FP": m["fp"], "FN": m["fn"], "TP": m["tp"],
                         "emotion_acc_%": round(100 * m["emotion_acc_genuine"], 2)
                         if "emotion_acc_genuine" in m else None})
    df = pd.DataFrame(rows)
    df.to_csv(runs / "results.csv", index=False)
    (runs / "results.md").write_text(df.to_markdown(index=False) if hasattr(df, "to_markdown")
                                     else df.to_string(index=False))
    print(df.to_string(index=False))
    if not df.empty:
        comparison_plot(df, runs / "comparison_eer.png")


def comparison_plot(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    models = list(dict.fromkeys(df.model))
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (cond, color) in enumerate([("clean", "#4C72B0"), ("telephone", "#DD8452")]):
        vals = [df[(df.model == m) & (df.condition == cond)]["eer_%"].iloc[0] for m in models]
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, label=cond, color=color)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, [m.replace(" (", "\n(").replace("AudioGuard ", "AudioGuard\n") for m in models], fontsize=8)
    ax.set_ylabel("EER (%)  - lower is better")
    ax.set_title("Equal Error Rate on the held-out test set")
    ax.legend(title="test condition")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
