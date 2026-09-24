"""Multi-objective decision threshold tuning on the validation split.

Scans 0.05 -> 0.95 (step 0.01) and computes:
  - Accuracy, Balanced Accuracy
  - Precision, Recall (Sensitivity), Specificity
  - F1, F2 (recall-weighted)
  - Youden's J  (J = Sensitivity + Specificity - 1 = TPR - FPR)
  - FAR / FRR  (False Acceptance / False Rejection Rates)
  - EER        (Equal Error Rate -- where FAR ? FRR)

Saves five operational threshold recommendations to results/threshold.json
and plots all metric curves to results/threshold_tuning_curves.png.

Optionally writes the chosen threshold back to .env (--update-env flag).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "utils"))

from model import load_checkpoint
from preprocessing import get_eval_transforms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_val_scores(
    checkpoint: Path, data_dir: Path, batch_size: int = 32
) -> tuple[list[int], list[float]]:
    """Return (true_labels, fake_scores) for the validation split."""
    transform  = get_eval_transforms()
    val_set    = datasets.ImageFolder(data_dir / "val", transform=transform)
    loader     = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)

    # ImageFolder sorts classes alphabetically: fake=0, real=1
    class_to_idx = val_set.class_to_idx
    print(f"  class_to_idx: {class_to_idx}")
    fake_idx = class_to_idx.get("fake", 0)

    model = load_checkpoint(checkpoint, torch.device("cpu"))
    labels: list[int]   = []
    fake_scores: list[float] = []
    with torch.no_grad():
        for images, targets in loader:
            probs = torch.softmax(model(images), dim=1)
            fake_scores.extend(probs[:, fake_idx].tolist())
            labels.extend(targets.tolist())

    # Convert labels so that fake=1, real=0 (standard binary convention)
    labels_binary = [1 if lbl == fake_idx else 0 for lbl in labels]
    return labels_binary, fake_scores


def compute_threshold_metrics(labels: list[int], scores: list[float]) -> list[dict]:
    """Sweep thresholds and compute all metrics for each candidate."""
    candidates = [round(t / 100, 2) for t in range(5, 96)]
    rows: list[dict] = []
    for thresh in candidates:
        preds = [1 if s >= thresh else 0 for s in scores]
        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0   # Recall / TPR
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0   # TNR
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0           # FPR  (False Acceptance Rate)
        frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0           # FNR  (False Rejection Rate)
        rows.append({
            "threshold":          thresh,
            "accuracy":           round(accuracy_score(labels, preds),               4),
            "balanced_accuracy":  round(balanced_accuracy_score(labels, preds),      4),
            "precision":          round(precision_score(labels, preds, zero_division=0), 4),
            "recall":             round(sensitivity,                                  4),
            "specificity":        round(specificity,                                  4),
            "f1":                 round(f1_score(labels, preds, zero_division=0),    4),
            "f2":                 round(fbeta_score(labels, preds, beta=2, zero_division=0), 4),
            "youden_j":           round(sensitivity + specificity - 1.0,             4),
            "far":                round(far,                                          4),
            "frr":                round(frr,                                          4),
            "eer_diff":           round(abs(far - frr),                              6),
        })
    return rows


def find_operational_thresholds(rows: list[dict]) -> dict:
    """Select recommended operational thresholds from the sweep results."""
    by = lambda key: max(rows, key=lambda r: r[key])
    eer_row = min(rows, key=lambda r: r["eer_diff"])

    # High-recall: threshold where recall ? 0.90 and precision is maximised
    high_recall_candidates = [r for r in rows if r["recall"] >= 0.90]
    hr90 = (
        max(high_recall_candidates, key=lambda r: r["precision"])
        if high_recall_candidates
        else by("recall")
    )

    # High-precision: threshold where precision ? 0.90 and recall is maximised
    high_prec_candidates = [r for r in rows if r["precision"] >= 0.90]
    hp90 = (
        max(high_prec_candidates, key=lambda r: r["recall"])
        if high_prec_candidates
        else by("precision")
    )

    return {
        "optimal_f1":           by("f1"),
        "optimal_f2":           by("f2"),
        "optimal_youden_j":     by("youden_j"),
        "optimal_balanced_acc": by("balanced_accuracy"),
        "optimal_eer":          eer_row,
        "high_recall_90":       hr90,
        "high_precision_90":    hp90,
    }


def plot_threshold_curves(rows: list[dict], optima: dict, save_path: Path) -> None:
    """Plot metric curves over thresholds with vertical markers for optima."""
    thresholds  = [r["threshold"]  for r in rows]
    precision   = [r["precision"]  for r in rows]
    recall      = [r["recall"]     for r in rows]
    f1          = [r["f1"]         for r in rows]
    f2          = [r["f2"]         for r in rows]
    accuracy    = [r["accuracy"]   for r in rows]
    bal_acc     = [r["balanced_accuracy"] for r in rows]
    youden      = [r["youden_j"]   for r in rows]
    far         = [r["far"]        for r in rows]
    frr         = [r["frr"]        for r in rows]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    fig.suptitle("Threshold Tuning Curves (Validation Set)", fontsize=14, fontweight="bold")

    # Panel 1: Precision, Recall, F1, F2
    ax = axes[0, 0]
    ax.plot(thresholds, precision, "b-",  label="Precision", linewidth=1.8)
    ax.plot(thresholds, recall,    "r-",  label="Recall",    linewidth=1.8)
    ax.plot(thresholds, f1,        "g-",  label="F1",        linewidth=2.2)
    ax.plot(thresholds, f2,        "m--", label="F2",        linewidth=1.8)
    ax.axvline(optima["optimal_f1"]["threshold"], color="g", linestyle=":", alpha=0.8,
               label=f'Best F1 @ {optima["optimal_f1"]["threshold"]}')
    ax.set_title("Precision / Recall / F-scores")
    ax.set_xlabel("Threshold")
    ax.set_ylim([0, 1])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 2: Accuracy & Balanced Accuracy
    ax = axes[0, 1]
    ax.plot(thresholds, accuracy, "b-", label="Accuracy",          linewidth=1.8)
    ax.plot(thresholds, bal_acc,  "r-", label="Balanced Accuracy",  linewidth=1.8)
    ax.axvline(optima["optimal_balanced_acc"]["threshold"], color="r", linestyle=":", alpha=0.8,
               label=f'Best Bal. Acc @ {optima["optimal_balanced_acc"]["threshold"]}')
    ax.set_title("Accuracy Metrics")
    ax.set_xlabel("Threshold")
    ax.set_ylim([0, 1])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 3: Youden's J statistic
    ax = axes[1, 0]
    ax.plot(thresholds, youden, "purple", linewidth=2, label="Youden's J")
    ax.axvline(optima["optimal_youden_j"]["threshold"], color="purple", linestyle=":", alpha=0.8,
               label=f'Best J @ {optima["optimal_youden_j"]["threshold"]}')
    ax.set_title("Youden's J Statistic (TPR ? FPR)")
    ax.set_xlabel("Threshold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 4: FAR / FRR / EER
    ax = axes[1, 1]
    ax.plot(thresholds, far, "r-",  linewidth=1.8, label="FAR (False Acceptance Rate)")
    ax.plot(thresholds, frr, "b-",  linewidth=1.8, label="FRR (False Rejection Rate)")
    eer_t = optima["optimal_eer"]["threshold"]
    ax.axvline(eer_t, color="k", linestyle="--", alpha=0.7,
               label=f"EER @ {eer_t} (|FAR?FRR| = {optima['optimal_eer']['eer_diff']:.4f})")
    ax.set_title("FAR / FRR and Equal Error Rate")
    ax.set_xlabel("Threshold")
    ax.set_ylim([0, 1])
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Threshold tuning curves saved -> {save_path}")


def update_env_threshold(env_path: Path, new_threshold: float) -> None:
    """Overwrite FAKE_THRESHOLD= in .env with the chosen threshold."""
    if not env_path.exists():
        print(f"Warning: .env not found at {env_path}, skipping update.")
        return
    lines = env_path.read_text(encoding="utf-8").splitlines(keepends=True)
    updated = []
    found = False
    for line in lines:
        if line.startswith("FAKE_THRESHOLD="):
            updated.append(f"FAKE_THRESHOLD={new_threshold}\n")
            found = True
        else:
            updated.append(line)
    if not found:
        updated.append(f"FAKE_THRESHOLD={new_threshold}\n")
    env_path.write_text("".join(updated), encoding="utf-8")
    print(f".env updated: FAKE_THRESHOLD={new_threshold}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data/processed_expanded",
        help="ImageFolder root (must contain val/ subdirectory)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "models/best_model.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--update-env",
        action="store_true",
        help="Automatically write the best F1 threshold to .env",
    )
    parser.add_argument(
        "--optimise-for",
        choices=["f1", "f2", "youden_j", "balanced_accuracy", "eer"],
        default="f1",
        help="Which metric determines the threshold written to .env (default: f1)",
    )
    args = parser.parse_args()

    print(f"Data dir  : {args.data_dir}")
    print(f"Checkpoint: {args.checkpoint}")

    # -- Collect scores ----------------------------------------------------
    labels, fake_scores = get_val_scores(args.checkpoint, args.data_dir, args.batch_size)
    print(f"Validation samples: {len(labels)}  "
          f"(fake: {sum(labels)}, real: {len(labels) - sum(labels)})")

    # -- Threshold sweep ---------------------------------------------------
    rows = compute_threshold_metrics(labels, fake_scores)

    # -- Find operational points -------------------------------------------
    optima = find_operational_thresholds(rows)

    # -- Save full sweep table ---------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sweep_path = args.output_dir / "threshold_sweep.json"
    sweep_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nFull sweep saved -> {sweep_path}")

    # -- Save operational thresholds ---------------------------------------
    threshold_path = args.output_dir / "threshold.json"
    threshold_path.write_text(json.dumps(optima, indent=2), encoding="utf-8")
    print(f"Operational thresholds saved -> {threshold_path}")
    print("\n-- Operational Threshold Recommendations --")
    for name, rec in optima.items():
        t   = rec["threshold"]
        f1  = rec["f1"]
        f2  = rec["f2"]
        j   = rec["youden_j"]
        print(f"  {name:25s}  threshold={t:.2f}  F1={f1:.4f}  F2={f2:.4f}  J={j:.4f}")

    # -- Plot --------------------------------------------------------------
    plot_threshold_curves(rows, optima, args.output_dir / "threshold_tuning_curves.png")

    # -- Update .env if requested ------------------------------------------
    if args.update_env:
        key_map = {
            "f1":               "optimal_f1",
            "f2":               "optimal_f2",
            "youden_j":         "optimal_youden_j",
            "balanced_accuracy":"optimal_balanced_acc",
            "eer":              "optimal_eer",
        }
        chosen_threshold = optima[key_map[args.optimise_for]]["threshold"]
        update_env_threshold(ROOT / ".env", chosen_threshold)

    print("\nThreshold tuning complete.")


if __name__ == "__main__":
    main()
