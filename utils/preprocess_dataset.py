"""Build a balanced, face-cropped ImageFolder dataset for CPU training."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
from tqdm import tqdm

try:
    from utils.preprocessing import detect_and_crop_face, load_face_cascade
except ModuleNotFoundError:
    from preprocessing import detect_and_crop_face, load_face_cascade

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = ("real", "fake")
SPLITS = ("train", "val", "test")


def find_class_images(raw_dir: Path) -> dict[str, list[Path]]:
    """Find images under any directory whose path contains real or fake."""
    images = {name: [] for name in CLASS_NAMES}
    for path in raw_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        matching_classes = [name for name in CLASS_NAMES if name in {part.lower() for part in path.parts}]
        if len(matching_classes) == 1:
            images[matching_classes[0]].append(path)
    return {name: sorted(paths) for name, paths in images.items()}


def prepare_valid_faces(paths: list[Path], limit: int, image_size: int, cascade, seed: int):
    """Validate and crop candidates before any split is made."""
    candidates = paths[:]
    random.Random(seed).shuffle(candidates)
    valid = []
    skipped = Counter()
    for source in tqdm(candidates, desc="detecting faces", unit="image"):
        image = cv2.imread(str(source))
        if image is None:
            skipped["unreadable"] += 1
            continue
        face = detect_and_crop_face(source, (image_size, image_size), cascade)
        if face is None:
            skipped["no_face"] += 1
            continue
        valid.append((source, face))
        if len(valid) == limit:
            break
    return valid, skipped


def split_items(items: list, seed: int) -> dict[str, list]:
    random.Random(seed).shuffle(items)
    total = len(items)
    train_end = round(total * 0.70)
    val_end = train_end + round(total * 0.15)
    return {"train": items[:train_end], "val": items[train_end:val_end], "test": items[val_end:]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--images-per-class", type=int, default=2000)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing processed directory")
    args = parser.parse_args()

    if args.images_per_class < 2:
        raise ValueError("--images-per-class must be at least 2")
    if args.image_size < 32:
        raise ValueError("--image-size must be at least 32")
    if not args.raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset not found: {args.raw_dir}. Run download_dataset.py first.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{args.output_dir} is not empty. Use --overwrite to rebuild it.")
    if args.output_dir.exists():
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True)

    discovered = find_class_images(args.raw_dir)
    counts = {name: len(paths) for name, paths in discovered.items()}
    missing = [name for name, count in counts.items() if count == 0]
    if missing:
        raise FileNotFoundError(
            f"Could not find {missing}. Found {counts}. Expected path components named real and fake."
        )
    available_limit = min(args.images_per_class, *(counts.values()))
    cascade = load_face_cascade()
    processed_by_class = {}
    skipped_by_class = {}

    for class_name in CLASS_NAMES:
        valid, skipped = prepare_valid_faces(
            discovered[class_name], available_limit, args.image_size, cascade, args.seed
        )
        if len(valid) < available_limit:
            print(f"{class_name}: only {len(valid)} valid face crops found; reducing both classes.")
        processed_by_class[class_name] = valid
        skipped_by_class[class_name] = dict(skipped)

    final_count = min(len(processed_by_class[name]) for name in CLASS_NAMES)
    if final_count < 2:
        raise RuntimeError("Fewer than two valid face crops per class were found.")
    if final_count < args.images_per_class:
        print(f"Using exactly {final_count} valid images per class to preserve balance.")

    manifest = {"seed": args.seed, "image_size": args.image_size, "requested_per_class": args.images_per_class,
                "actual_per_class": final_count, "classes": {}, "skipped": skipped_by_class}
    for class_name in CLASS_NAMES:
        splits = split_items(processed_by_class[class_name][:final_count], args.seed)
        manifest["classes"][class_name] = {}
        for split_name, items in splits.items():
            destination = args.output_dir / split_name / class_name
            destination.mkdir(parents=True, exist_ok=True)
            for index, (_, face) in enumerate(items):
                target = destination / f"{class_name}_{index:05d}.jpg"
                if not cv2.imwrite(str(target), cv2.cvtColor(face, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Could not write {target}")
            manifest["classes"][class_name][split_name] = len(items)

    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Finished: {final_count * 2} balanced processed images in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
