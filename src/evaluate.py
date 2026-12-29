"""Evaluation: metrics, classification report, confusion matrix, per-image predictions."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, top_k_accuracy_score


@torch.no_grad()
def predict(model, loader, device, amp_dtype=None, tta: bool = False):
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
            p = logits.float().softmax(1)
            if tta:
                logits_flip = model(torch.flip(x, dims=[-1]))
                p = 0.5 * (p + logits_flip.float().softmax(1))
        probs.append(p.cpu())
        targets.append(y)
    return torch.cat(probs).numpy(), torch.cat(targets).numpy()


def summarize(probs: np.ndarray, targets: np.ndarray, classes: list[str], out_dir: Path, paths: list[str] | None = None, tag: str = "test") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = probs.argmax(1)
    labels = list(range(len(classes)))
    metrics = {
        "accuracy": float(accuracy_score(targets, preds)),
        "top5_accuracy": float(top_k_accuracy_score(targets, probs, k=5, labels=labels)),
        "macro_f1": float(f1_score(targets, preds, average="macro")),
        "weighted_f1": float(f1_score(targets, preds, average="weighted")),
        "n": int(len(targets)),
    }
    (out_dir / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2))

    report = classification_report(targets, preds, labels=labels, target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out_dir / f"{tag}_classification_report.csv")

    cm = confusion_matrix(targets, preds, labels=labels)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(out_dir / f"{tag}_confusion_matrix.csv")
    _plot_cm(cm, classes, out_dir / f"{tag}_confusion_matrix.png")

    # Top confused pairs, for error analysis
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = [(classes[i], classes[j], int(off[i, j])) for i, j in zip(*np.unravel_index(np.argsort(off, axis=None)[::-1], off.shape)) if off[i, j] > 0][:20]
    pd.DataFrame(pairs, columns=["true", "pred", "count"]).to_csv(out_dir / f"{tag}_top_confusions.csv", index=False)

    if paths is not None:
        pd.DataFrame({
            "path": paths, "true": [classes[t] for t in targets], "pred": [classes[p] for p in preds],
            "confidence": probs.max(1), "correct": preds == targets,
        }).to_csv(out_dir / f"{tag}_predictions.csv", index=False)
    return metrics


def _plot_cm(cm: np.ndarray, classes: list[str], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(norm, xticklabels=classes, yticklabels=classes, cmap="Blues", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "recall"})
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized confusion matrix")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
