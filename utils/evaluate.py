"""Evaluate a trained checkpoint on one or two test sets and save metrics + plots.

By default evaluates on data/processed_expanded/test (in-domain).
Pass --separate-test-dir data/separate_test to additionally evaluate on the
independent held-out set, producing a side-by-side ROC comparison plot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

try:
    from utils.model import load_checkpoint
    from utils.metrics import (
        evaluate_on_test_set,
        plot_confusion_matrix,
        plot_metrics_summary,
        plot_roc_curve,
    )
    from utils.preprocessing import get_eval_transforms
except ModuleNotFoundError:
    from model import load_checkpoint
    from metrics import (
        evaluate_on_test_set,
        plot_confusion_matrix,
        plot_metrics_summary,
        plot_roc_curve,
    )
    from preprocessing import get_eval_transforms

from sklearn.metrics import roc_curve, auc


def make_test_loader(directory: Path, batch_size: int) -> DataLoader:
    """Return a deterministic DataLoader for an ImageFolder directory."""
    return DataLoader(
        datasets.ImageFolder(directory, transform=get_eval_transforms()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


def plot_roc_comparison(
    labels_a, probs_a, name_a: str,
    labels_b, probs_b, name_b: str,
    save_path: Path,
) -> None:
    """Overlay two ROC curves on a single plot for visual comparison."""
    fpr_a, tpr_a, _ = roc_curve(labels_a, probs_a)
    fpr_b, tpr_b, _ = roc_curve(labels_b, probs_b)
    auc_a = auc(fpr_a, tpr_a)
    auc_b = auc(fpr_b, tpr_b)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr_a, tpr_a, "b-",  linewidth=2,
             label=f"{name_a} (AUC = {auc_a:.3f})")
    plt.plot(fpr_b, tpr_b, "r--", linewidth=2,
             label=f"{name_b} (AUC = {auc_b:.3f})")
    plt.plot([0, 1], [0, 1], "k:", linewidth=1, label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"ROC comparison saved -> {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed_expanded"),
        help="Primary ImageFolder root; evaluates on <data-dir>/test/",
    )
    parser.add_argument(
        "--separate-test-dir",
        type=Path,
        default=None,
        help="Optional second ImageFolder test directory (e.g. data/separate_test)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/best_model.pt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device : {device}")
    print(f"Checkpoint   : {args.checkpoint}")

    model = load_checkpoint(args.checkpoint, device)

    # -- Primary (in-domain) test set -------------------------------------
    primary_test = args.data_dir / "test"
    print(f"\n[Primary test set]  {primary_test}")
    primary_loader = make_test_loader(primary_test, args.batch_size)
    metrics_p, labels_p, preds_p, probs_p = evaluate_on_test_set(
        model, primary_loader, device
    )
    print(json.dumps(metrics_p, indent=2))

    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics_p, indent=2), encoding="utf-8"
    )
    plot_confusion_matrix(
        labels_p, preds_p,
        save_path=args.output_dir / "confusion_matrix.png",
    )
    plot_roc_curve(
        labels_p, probs_p,
        save_path=args.output_dir / "roc_curve.png",
    )
    plot_metrics_summary(
        metrics_p,
        save_path=args.output_dir / "metrics_summary.png",
    )

    # -- Separate (unseen) test set ----------------------------------------
    if args.separate_test_dir is not None and args.separate_test_dir.exists():
        print(f"\n[Separate test set] {args.separate_test_dir}")
        sep_loader = make_test_loader(args.separate_test_dir, args.batch_size)
        metrics_s, labels_s, preds_s, probs_s = evaluate_on_test_set(
            model, sep_loader, device
        )
        print(json.dumps(metrics_s, indent=2))

        (args.output_dir / "separate_test_metrics.json").write_text(
            json.dumps(metrics_s, indent=2), encoding="utf-8"
        )
        plot_confusion_matrix(
            labels_s, preds_s,
            save_path=args.output_dir / "confusion_matrix_separate.png",
        )
        plot_roc_curve(
            labels_s, probs_s,
            save_path=args.output_dir / "roc_curve_separate.png",
        )

        # Side-by-side ROC comparison
        plot_roc_comparison(
            labels_p, probs_p, "In-Domain Test",
            labels_s, probs_s, "Separate (Unseen) Test",
            save_path=args.output_dir / "roc_curve_comparison.png",
        )

        # Delta summary
        print("\n[Generalisation delta]")
        delta = {
            k: round(metrics_s.get(k, 0) - metrics_p.get(k, 0), 4)
            for k in metrics_p
        }
        print(json.dumps(delta, indent=2))
        (args.output_dir / "generalisation_delta.json").write_text(
            json.dumps(delta, indent=2), encoding="utf-8"
        )
    elif args.separate_test_dir is not None:
        print(
            f"\nWarning: --separate-test-dir '{args.separate_test_dir}' not found. "
            "Run utils/prepare_separate_test.py first."
        )

    print("\nEvaluation complete. All outputs written to:", args.output_dir.resolve())


if __name__ == "__main__":
    main()
