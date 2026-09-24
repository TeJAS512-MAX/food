"""Shared lightweight MobileNetV2 model and checkpoint helpers."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


IMAGE_SIZE = 128
CLASS_NAMES = ["fake", "real"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_model(pretrained: bool = True, freeze_backbone: bool = True) -> nn.Module:
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)
    if freeze_backbone:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    model.classifier[1] = nn.Linear(model.last_channel, len(CLASS_NAMES))
    return model


def save_checkpoint(model: nn.Module, path: Path, epoch: int, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "epoch": epoch, "metrics": metrics}, path)


def load_checkpoint(path: Path, device: torch.device) -> nn.Module:
    model = build_model(pretrained=False, freeze_backbone=False)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model
