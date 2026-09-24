"""Manual Grad-CAM implementation for the shared MobileNetV2 model."""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch


class GradCAM:
    
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activations)
        target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, _, __, output):
        self.activations = output

    def _save_gradients(self, _, __, grad_output):
        self.gradients = grad_output[0]
    
    def generate_heatmap(self, input_tensor, target_class_idx=None):
        """
        Generate Grad-CAM heatmap for input.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class_idx: Class index to generate heatmap for.
                              If None, uses predicted class.
        
        Returns:
            heatmap: numpy array (H, W) with values in [0, 1]
        """
        self.model.zero_grad(set_to_none=True)
        output = self.model(input_tensor)
        if target_class_idx is None:
            target_class_idx = int(output.argmax(dim=1).item())
        output[:, target_class_idx].sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze(0)
        cam = torch.relu(cam).detach().cpu().numpy()
        cam -= cam.min()
        maximum = cam.max()
        if maximum > 0:
            cam /= maximum
        return cv2.resize(cam, (input_tensor.shape[-1], input_tensor.shape[-2]))
    
    @staticmethod
    def overlay_heatmap(original_image, heatmap, alpha=0.45):
        """
        Overlay heatmap on original image for visualization.
        
        Args:
            original_image: numpy array (H, W, 3) in [0, 255]
            heatmap: numpy array (H, W) in [0, 1]
            alpha: Blending factor
            colormap: OpenCV colormap
        
        Returns:
            Blended image (H, W, 3)
        """
        # Normalize heatmap to [0, 255]
        heatmap_uint8 = np.uint8(np.clip(heatmap, 0, 1) * 255)
        colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        return np.uint8((1 - alpha) * original_image + alpha * colored)


def visualize_prediction(image, heatmap, predicted_label, confidence, output_path=None):
    """
    Create a figure showing: original image, heatmap, and overlay.
    
    Args:
        image: numpy array (H, W, 3) in [0, 255]
        heatmap: numpy array (H, W) in [0, 1]
        predicted_label: str ('REAL' or 'FAKE')
        confidence: float in [0, 1]
        output_path: Optional path to save figure
    
    Returns:
        Figure as numpy array if output_path is None, else saves to disk
    """
    overlay = GradCAM.overlay_heatmap(image, heatmap)
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(overlay)
    axes[2].set_title(f"{predicted_label} ({confidence:.1%})")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
    return figure
