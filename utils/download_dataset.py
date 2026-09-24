"""Download and safely extract the Kaggle 140k Real and Fake Faces dataset."""

from pathlib import Path
import argparse
import subprocess
import sys
import zipfile

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


DATASET_SLUG = "xhlulu/140k-real-and-fake-faces"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--dataset", default=DATASET_SLUG)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "dataset.zip"
    if archive.exists():
        archive.unlink()
    command = [
        sys.executable, "-m", "kaggle", "datasets", "download", "-d", args.dataset,
        "-p", str(args.output),
    ]
    print("Downloading dataset from Kaggle...")
    subprocess.run(command, check=True)

    downloaded = sorted(
        (path for path in args.output.glob("*.zip") if path.name != archive.name),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not downloaded:
        raise FileNotFoundError(f"Kaggle did not create a zip file in {args.output}")
    downloaded[0].replace(archive)

    print(f"Extracting {archive}...")
    with zipfile.ZipFile(archive) as zip_file:
        zip_file.extractall(args.output)
    try:
        archive.unlink()
    except PermissionError:
        print(f"Warning: Windows is still using {archive}; leaving it in place.")
    counts = {}
    for class_name in ("real", "fake"):
        counts[class_name] = sum(
            1 for path in args.output.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            and class_name in {part.lower() for part in path.parts}
        )
    if not counts["real"] or not counts["fake"]:
        raise RuntimeError(
            f"Extraction completed, but real/fake folders were not found. Counts: {counts}. "
            "Inspect data/raw and pass the correct dataset slug with --dataset if needed."
        )
    print(f"Dataset extracted to {args.output.resolve()}")
    print(f"Discovered images: real={counts['real']}, fake={counts['fake']}")


if __name__ == "__main__":
    main()
