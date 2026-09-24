"""CPU-friendly MobileNetV2 training entry point with augmentation, LR scheduling, and curve plots."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

try:
    from utils.model import build_model, save_checkpoint, load_checkpoint
    from utils.preprocessing import get_train_transforms, get_eval_transforms
except ModuleNotFoundError:
    from model import build_model, save_checkpoint, load_checkpoint
    from preprocessing import get_train_transforms, get_eval_transforms


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------

def make_loader(path: Path, batch_size: int, shuffle: bool, augment: bool = False) -> DataLoader:
    """Return an ImageFolder DataLoader with optional augmentation."""
    transform = get_train_transforms() if augment else get_eval_transforms()
    return DataLoader(
        datasets.ImageFolder(path, transform=transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
    )

def make_subset_loader(path: Path, batch_size: int, shuffle: bool, limit: int, augment: bool = False) -> DataLoader:
    dataset = datasets.ImageFolder(path, transform=get_train_transforms() if augment else get_eval_transforms())
    indices = torch.randperm(len(dataset))[:limit].tolist()
    subset = torch.utils.data.Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
    )


# ---------------------------------------------------------------------------
# Fine-tuning helpers
# ---------------------------------------------------------------------------

def unfreeze_last_blocks(model, block_count: int) -> None:
    """Unfreeze the last *block_count* feature blocks for fine-tuning."""
    if block_count <= 0:
        return
    for block in list(model.features.children())[-block_count:]:
        for parameter in block.parameters():
            parameter.requires_grad = True


# ---------------------------------------------------------------------------
# Single epoch runner
# ---------------------------------------------------------------------------

def run_epoch(model, data_loader, loss_fn, optimizer, device, training: bool):
    """Run one pass over data_loader.  Returns (avg_loss, accuracy)."""
    model.train(training)
    total_loss = total_correct = total_items = 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for images, labels in tqdm(data_loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss    += loss.item() * labels.size(0)
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_items   += labels.size(0)
    return total_loss / total_items, total_correct / total_items


# ---------------------------------------------------------------------------
# Training-curve plot
# ---------------------------------------------------------------------------

def plot_training_curves(history: list[dict], save_path: Path) -> None:
    """Save a two-panel plot: Loss (left) and Accuracy (right) over epochs."""
    epochs      = [row["epoch"]          for row in history]
    train_loss  = [row["train_loss"]     for row in history]
    val_loss    = [row["val_loss"]       for row in history]
    train_acc   = [row["train_accuracy"] for row in history]
    val_acc     = [row["val_accuracy"]   for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History", fontsize=14, fontweight="bold")

    # Loss
    ax1.plot(epochs, train_loss, "b-o", label="Train Loss", linewidth=2, markersize=5)
    ax1.plot(epochs, val_loss,   "r-s", label="Val Loss",   linewidth=2, markersize=5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss per Epoch")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Accuracy
    ax2.plot(epochs, train_acc, "b-o", label="Train Acc", linewidth=2, markersize=5)
    ax2.plot(epochs, val_acc,   "r-s", label="Val Acc",   linewidth=2, markersize=5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy per Epoch")
    ax2.set_ylim([0, 1])
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",         type=Path, default=Path("data/processed_expanded"),
                        help="ImageFolder root directory (must contain train/ and val/ sub-directories)")
    parser.add_argument("--epochs",           type=int,  default=15,
                        help="Maximum number of training epochs (default: 15)")
    parser.add_argument("--batch-size",       type=int,  default=32,
                        help="Mini-batch size (default: 32)")
    parser.add_argument("--patience",         type=int,  default=4,
                        help="Early-stopping patience in epochs (default: 4)")
    parser.add_argument("--seed",             type=int,  default=42)
    parser.add_argument("--augment",          action="store_true", default=True,
                        help="Enable training augmentations (default: True)")
    parser.add_argument("--no-augment",       action="store_false", dest="augment",
                        help="Disable training augmentations")
    parser.add_argument("--fine-tune-blocks", type=int,  default=0,
                        help="Number of MobileNetV2 feature blocks to unfreeze for fine-tuning")
    parser.add_argument("--resume",           type=Path, default=None,
                        help="Path to a checkpoint to resume training from")
    parser.add_argument("--limit",            type=int,  default=0,
                        help="Limit the dataset size for fast fine-tuning")
    parser.add_argument("--lr",               type=float, default=1e-3,
                        help="Initial learning rate (default: 1e-3)")
    parser.add_argument("--min-lr",           type=float, default=1e-5,
                        help="Minimum LR for CosineAnnealingLR (default: 1e-5)")
    args = parser.parse_args()

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Dataset     : {args.data_dir.resolve()}")
    print(f"Epochs      : {args.epochs}  |  Patience: {args.patience}")
    print(f"Batch size  : {args.batch_size}  |  LR: {args.lr} -> {args.min_lr}")
    print(f"Augmentation: {args.augment}")

    # ---- Data ----
    if args.limit > 0:
        print(f"Limiting dataset to {args.limit} samples per split")
        train_loader = make_subset_loader(args.data_dir / "train", args.batch_size, True, args.limit, args.augment)
        val_loader   = make_subset_loader(args.data_dir / "val",   args.batch_size, False, args.limit, False)
    else:
        train_loader = make_loader(args.data_dir / "train", args.batch_size, True,  args.augment)
        val_loader   = make_loader(args.data_dir / "val",   args.batch_size, False, False)
    print(f"Train: {len(train_loader.dataset)} images  |  Val: {len(val_loader.dataset)} images")

    # ---- Model ----
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        model = load_checkpoint(args.resume, device)
        # Re-freeze the backbone initially, as unfreeze_last_blocks will unfreeze the requested blocks
        for param in model.features.parameters():
            param.requires_grad = False
    else:
        model = build_model(pretrained=True, freeze_backbone=True).to(device)
        
    unfreeze_last_blocks(model, args.fine_tune_blocks)

    # ---- Optimizer & Scheduler ----
    loss_fn   = nn.CrossEntropyLoss()
    optimizer = Adam(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    # ---- Training loop ----
    best_val_loss = float("inf")
    stale_epochs  = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer, device, True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   loss_fn, optimizer, device, False)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        row = {
            "epoch":          epoch,
            "train_loss":     round(train_loss, 6),
            "train_accuracy": round(train_acc,  6),
            "val_loss":       round(val_loss,   6),
            "val_accuracy":   round(val_acc,    6),
            "lr":             round(current_lr, 8),
        }
        history.append(row)
        print(json.dumps(row))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stale_epochs  = 0
            save_checkpoint(model, Path("models/best_model.pt"), epoch, row)
            print(f"  ? New best model saved (val_loss={val_loss:.4f})")
        else:
            stale_epochs += 1
            print(f"  - No improvement ({stale_epochs}/{args.patience})")
            if stale_epochs >= args.patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    # ---- Save artefacts ----
    Path("models").mkdir(exist_ok=True)
    history_path = Path("models/training_history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Saved history -> {history_path}")

    plot_training_curves(history, Path("results/training_curves.png"))
    print("Done. Best val_loss = {:.4f}".format(best_val_loss))


if __name__ == "__main__":
    main()
