"""Extract a separate, never-before-seen test dataset from the raw test split.

This script harvests face-cropped images directly from
  data/raw/real_vs_fake/real-vs-fake/test/{real,fake}/
which has ZERO overlap with both data/processed/ and data/processed_expanded/
(those were built exclusively from the train/ and valid/ splits).

Output: data/separate_test/{real,fake}/ with an accompanying manifest.json.
Run ONCE before training to lock in the independent evaluation set.
"""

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-test-dir",
        type=Path,
        default=Path("data/raw/real_vs_fake/real-vs-fake/test"),
        help="Raw dataset test split root (must contain real/ and fake/ subdirectories)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/separate_test"),
        help="Destination ImageFolder root for the separate test set",
    )
    parser.add_argument(
        "--images-per-class",
        type=int,
        default=500,
        help="Number of face-cropped images to collect per class (default: 500)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Output face-crop resolution (default: 128)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=99,
        help="Random seed for candidate shuffling (different from training seed)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete and recreate an existing output directory",
    )
    args = parser.parse_args()

    # ---- Validation ----
    if not args.raw_test_dir.exists():
        raise FileNotFoundError(
            f"Raw test directory not found: {args.raw_test_dir}\n"
            "Make sure the Kaggle dataset is extracted at data/raw/real_vs_fake/"
        )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if not args.overwrite:
            print(
                f"{args.output_dir} already exists and is not empty.\n"
                "Use --overwrite to rebuild it."
            )
            return
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Face detection cascade ----
    cascade = load_face_cascade()
    manifest = {
        "seed": args.seed,
        "image_size": args.image_size,
        "requested_per_class": args.images_per_class,
        "source": str(args.raw_test_dir),
        "classes": {},
        "skipped": {},
    }

    for class_name in CLASS_NAMES:
        class_src = args.raw_test_dir / class_name
        if not class_src.exists():
            raise FileNotFoundError(
                f"Expected class subdirectory not found: {class_src}"
            )

        # Collect and shuffle candidates
        candidates = [
            p for p in sorted(class_src.iterdir())
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        random.Random(args.seed).shuffle(candidates)
        print(
            f"\n[{class_name}] Found {len(candidates):,} candidate images. "
            f"Targeting {args.images_per_class} with valid faces."
        )

        # Detect faces and collect valid crops
        valid: list[tuple[Path, object]] = []
        skipped = Counter()
        for src_path in tqdm(candidates, desc=f"  {class_name}", unit="img"):
            if len(valid) >= args.images_per_class:
                break
            face = detect_and_crop_face(src_path, (args.image_size, args.image_size), cascade)
            if face is None:
                skipped["no_face"] += 1
                continue
            valid.append((src_path, face))

        # Write crops to output directory
        dest_dir = args.output_dir / class_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        for idx, (_, face) in enumerate(valid):
            out_path = dest_dir / f"{class_name}_{idx:05d}.jpg"
            if not cv2.imwrite(
                str(out_path),
                cv2.cvtColor(face, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            ):
                raise OSError(f"Could not write face crop: {out_path}")

        manifest["classes"][class_name] = len(valid)
        manifest["skipped"][class_name] = dict(skipped)
        print(f"  -> {len(valid)} valid faces written to {dest_dir}")

    # ---- Balance to the smaller class ----
    counts = list(manifest["classes"].values())
    if len(set(counts)) > 1:
        min_count = min(counts)
        print(
            f"\nClasses are imbalanced ({counts}); truncating both to {min_count} "
            "to keep the test set balanced."
        )
        for class_name in CLASS_NAMES:
            class_dir = args.output_dir / class_name
            all_files = sorted(class_dir.glob("*.jpg"))
            for f in all_files[min_count:]:
                f.unlink()
            manifest["classes"][class_name] = min_count

    # ---- Write manifest ----
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest written -> {manifest_path}")
    print(json.dumps(manifest, indent=2))
    total = sum(manifest["classes"].values())
    print(
        f"\nDone. {total} balanced face crops saved to {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
