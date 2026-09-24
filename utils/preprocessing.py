"""
Preprocessing utilities: face detection, cropping, resizing, normalization,
and training/evaluation transform builders with augmentations.
"""

import io
import random

import cv2
import numpy as np
from pathlib import Path

# Haar Cascade for face detection (lightweight, CPU-friendly)
FACE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'


def load_face_cascade():
    """Load OpenCV Haar Cascade for face detection."""
    cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    if cascade.empty():
        raise RuntimeError("Haar Cascade not found. OpenCV installation issue.")
    return cascade


def detect_and_crop_face(image_path, target_size=(128, 128), cascade=None):
    """
    Detect face in image using Haar Cascade, crop, and resize.
    
    Args:
        image_path: Path to image file
        target_size: Tuple (height, width) for output
        cascade: OpenCV CascadeClassifier (if None, loads default)
    
    Returns:
        Cropped face as numpy array (H, W, 3) or None if no face detected
    """
    if cascade is None:
        cascade = load_face_cascade()
    
    # Load image
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    # Convert to grayscale for detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    
    if len(faces) == 0:
        return None
    
    # Select the largest detected face for consistent single-face inference.
    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    
    # Crop face region with small margin
    margin = int(0.1 * w)
    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(img.shape[1], x + w + margin)
    y2 = min(img.shape[0], y + h + margin)
    
    face_crop = img[y1:y2, x1:x2]
    
    # Resize to target size
    face_resized = cv2.resize(face_crop, target_size, interpolation=cv2.INTER_LINEAR)
    
    # Convert BGR to RGB
    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
    
    return face_rgb


def normalize_image(image_array, mean=None, std=None):
    """
    Normalize image to [0, 1] or standardize using mean/std.
    
    Args:
        image_array: numpy array (H, W, 3) with values in [0, 255]
        mean: ImageNet mean for normalization
        std: ImageNet std for normalization
    
    Returns:
        Normalized image as numpy array
    """
    # Convert to float and scale to [0, 1]
    image_float = image_array.astype(np.float32) / 255.0
    
    if mean is not None and std is not None:
        # ImageNet normalization
        mean = np.array(mean).reshape(1, 1, 3)
        std = np.array(std).reshape(1, 1, 3)
        image_float = (image_float - mean) / std
    
    return image_float


def preprocess_image(image_path, target_size=(128, 128), cascade=None):
    """
    Full preprocessing pipeline: detect face -> crop -> resize -> normalize.
    
    Args:
        image_path: Path to image file
        target_size: Output size (height, width)
        cascade: Optional CascadeClassifier
    
    Returns:
        Preprocessed image (H, W, 3) as numpy array or None if failed
    """
    face = detect_and_crop_face(image_path, target_size, cascade)
    if face is None:
        return None
    
    # Normalize to [0, 1]
    normalized = normalize_image(face)
    
    return normalized


def load_dataset_subset(data_dir, subset_size=5000, split_ratio=(0.7, 0.15, 0.15)):
    """Return a capped list of images from each class directory."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(data_dir)
    if abs(sum(split_ratio) - 1.0) > 1e-6:
        raise ValueError("split_ratio must sum to 1")
    return {
        class_name: sorted(
            path for path in (data_dir / class_name).rglob("*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        )[:subset_size // 2]
        for class_name in ("real", "fake")
    }


def create_data_loaders(train_dir, val_dir, test_dir, batch_size=32):
    """Create ImageFolder DataLoaders for train, validation, and test data."""
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return tuple(
        DataLoader(
            datasets.ImageFolder(directory, transform=transform),
            batch_size=batch_size,
            shuffle=directory == train_dir,
            num_workers=0,
        )
        for directory in (train_dir, val_dir, test_dir)
    )


# ---------------------------------------------------------------------------
# ImageNet statistics (for normalization)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class RandomJPEGCompression:
    """Simulate JPEG compression artifacts by re-encoding at a random quality.

    Args:
        quality_range: (min_q, max_q) - lower quality = more blocking artifacts.
        p: probability of applying the transform.
    """

    def __init__(self, quality_range=(35, 85), p=0.4):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img):
        """Apply JPEG compression to a PIL Image and return a PIL Image."""
        if random.random() >= self.p:
            return img
        from PIL import Image
        buffer = io.BytesIO()
        quality = random.randint(*self.quality_range)
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")

    def __repr__(self):
        return (f"{self.__class__.__name__}("
                f"quality_range={self.quality_range}, p={self.p})")


def get_train_transforms(image_size: int = 128):
    """Build the training augmentation transform pipeline.

    Augmentations included:
    - Random resized crop  : framing/scale variations
    - Horizontal flip      : left/right symmetry
    - Colour jitter        : brightness, contrast, saturation, hue shifts
    - Gaussian blur        : camera softness, lens blur, motion blur
    - JPEG compression     : social-media recompression artifacts
    - ImageNet normalisation
    """
    from torchvision import transforms
    return transforms.Compose([
        transforms.RandomResizedCrop(
            image_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.25, contrast=0.25, saturation=0.15, hue=0.03
        ),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=(3, 5), sigma=(0.1, 1.8))],
            p=0.4,
        ),
        RandomJPEGCompression(quality_range=(35, 85), p=0.4),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_eval_transforms(image_size: int = 128):
    """Build the deterministic evaluation/validation/test transform pipeline.

    No stochastic operations - identical preprocessing every run so that
    validation and test metrics are reproducible and comparable.
    """
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
