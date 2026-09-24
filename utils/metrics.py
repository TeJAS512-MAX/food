"""
Evaluation metrics and visualization for deepfake detection.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, roc_auc_score
)
from pathlib import Path


def compute_metrics(y_true, y_pred, y_pred_proba=None):
    """
    Compute standard classification metrics.
    
    Args:
        y_true: Ground truth labels (0 or 1)
        y_pred: Predicted labels (0 or 1)
        y_pred_proba: Predicted probabilities for ROC-AUC (optional)
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, class_names=['REAL', 'FAKE'], save_path=None):
    """
    Plot and optionally save confusion matrix.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        save_path: Optional path to save figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.close()


def plot_roc_curve(y_true, y_pred_proba, save_path=None):
    """
    Plot ROC curve.
    
    Args:
        y_true: Ground truth labels
        y_pred_proba: Predicted probabilities for positive class
        save_path: Optional path to save figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    
    plt.close()


def plot_metrics_summary(metrics, save_path=None):
    """
    Create a bar plot of key metrics.
    
    Args:
        metrics: Dictionary of metrics
        save_path: Optional path to save figure
    """
    plt.figure(figsize=(10, 6))
    names = list(metrics.keys())
    values = list(metrics.values())
    plt.bar(names, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(names)])
    plt.ylabel('Score')
    plt.title('Model Performance Metrics')
    plt.ylim([0, 1])
    for i, v in enumerate(values):
        plt.text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Metrics summary saved to {save_path}")
    
    plt.close()


def evaluate_on_test_set(model, test_loader, device):
    """Return labels, predictions, probabilities, and aggregate metrics."""
    import torch
    model.eval()
    labels, predictions, probabilities = [], [], []
    with torch.no_grad():
        for images, targets in test_loader:
            output = model(images.to(device))
            probability = torch.softmax(output, dim=1)[:, 1]
            labels.extend(targets.numpy())
            predictions.extend(output.argmax(1).cpu().numpy())
            probabilities.extend(probability.cpu().numpy())
    return compute_metrics(labels, predictions, probabilities), labels, predictions, probabilities


def test_generalization_across_methods(model, test_sets_dict, device):
    """Evaluate the same model on multiple ImageFolder test sets."""
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.Resize((128, 128)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    results = {}
    for name, directory in test_sets_dict.items():
        loader = DataLoader(datasets.ImageFolder(directory, transform=transform),
                            batch_size=16, shuffle=False, num_workers=0)
        results[name] = evaluate_on_test_set(model, loader, device)[0]
    return results
