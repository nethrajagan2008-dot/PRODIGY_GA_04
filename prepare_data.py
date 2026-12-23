"""Download the official CMP Facades pix2pix dataset (or create a synthetic fallback).

Usage:
    python prepare_data.py                  # Download official CMP Facades dataset
    python prepare_data.py --synthetic      # Generate offline synthetic paired dataset
"""

from __future__ import annotations

import argparse
import random
import tarfile
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

FACADES_URL = "https://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz"


def download_facades(data_root: Path) -> Path:
    """Download and extract the official CMP Facades paired dataset."""
    dataset_dir = data_root / "facades"
    if (dataset_dir / "train").is_dir() and (dataset_dir / "val").is_dir():
        train_count = len(list((dataset_dir / "train").glob("*.jpg")))
        val_count = len(list((dataset_dir / "val").glob("*.jpg")))
        if train_count > 0 and val_count > 0:
            print(f"Dataset already present at {dataset_dir} (train={train_count}, val={val_count}).")
            return dataset_dir

    data_root.mkdir(parents=True, exist_ok=True)
    archive_path = data_root / "facades.tar.gz"

    print(f"Downloading {FACADES_URL} ...")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            pct = min(100.0, block_num * block_size * 100.0 / total_size)
            print(f"\rProgress: {pct:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(FACADES_URL, archive_path, reporthook=_progress)
    print("\nExtracting archive...")

    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=data_root, filter="data")

    archive_path.unlink(missing_ok=True)
    train_count = len(list((dataset_dir / "train").glob("*.jpg")))
    val_count = len(list((dataset_dir / "val").glob("*.jpg")))
    test_count = len(list((dataset_dir / "test").glob("*.jpg")))
    print(f"Ready: {dataset_dir} (train={train_count}, val={val_count}, test={test_count})")
    return dataset_dir


def _make_synthetic_facade_pair(size: int, rng: random.Random) -> Image.Image:
    """Create a synthetic [rendered_facade | semantic_label] pair for offline tests."""
    photo = Image.new("RGB", (size, size), color=(215, 198, 172))
    label = Image.new("RGB", (size, size), color=(24, 52, 168))  # background wall label

    dp = ImageDraw.Draw(photo)
    dl = ImageDraw.Draw(label)

    # Slight per-building wall tone variation
    wall_rgb = (rng.randint(185, 228), rng.randint(165, 210), rng.randint(140, 185))
    dp.rectangle([0, 0, size, size], fill=wall_rgb)

    # Cornice / roof band
    roof_h = size // 8
    dp.rectangle([0, 0, size, roof_h], fill=(120, 88, 68))
    dl.rectangle([0, 0, size, roof_h], fill=(20, 190, 220))

    # Window grid
    rows = rng.randint(2, 3)
    cols = rng.randint(3, 4)
    margin_x = size // 12
    margin_y = roof_h + size // 14
    cell_w = (size - 2 * margin_x) // cols
    cell_h = (size - margin_y - size // 5) // rows

    for r in range(rows):
        for c in range(cols):
            x0 = margin_x + c * cell_w + cell_w // 6
            y0 = margin_y + r * cell_h + cell_h // 6
            x1 = margin_x + (c + 1) * cell_w - cell_w // 6
            y1 = margin_y + (r + 1) * cell_h - cell_h // 6

            # Rendered window with frame and sky reflection
            dp.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(242, 238, 228))
            dp.rectangle([x0, y0, x1, y1], fill=(58, 86, 118))
            mx = (x0 + x1) // 2
            my = (y0 + y1) // 2
            dp.line([mx, y0, mx, y1], fill=(242, 238, 228), width=2)
            dp.line([x0, my, x1, my], fill=(242, 238, 228), width=2)

            # Semantic label for window
            dl.rectangle([x0, y0, x1, y1], fill=(250, 90, 25))

    # Door on ground floor
    door_w = size // 6
    door_h = size // 6
    dx0 = rng.randint(margin_x, size - margin_x - door_w)
    dy0 = size - door_h
    dp.rectangle([dx0 - 2, dy0 - 2, dx0 + door_w + 2, size], fill=(235, 228, 215))
    dp.rectangle([dx0, dy0, dx0 + door_w, size], fill=(102, 58, 36))
    dl.rectangle([dx0, dy0, dx0 + door_w, size], fill=(245, 215, 35))

    pair = Image.new("RGB", (size * 2, size))
    pair.paste(photo, (0, 0))
    pair.paste(label, (size, 0))
    return pair


def generate_synthetic(data_root: Path, train_count: int = 80, val_count: int = 16, size: int = 256) -> Path:
    """Generate a synthetic paired facade dataset for offline smoke tests."""
    dataset_dir = data_root / "synthetic_facades"
    rng = random.Random(42)

    for split, count in (("train", train_count), ("val", val_count)):
        split_dir = dataset_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            img = _make_synthetic_facade_pair(size=size, rng=rng)
            img.save(split_dir / f"{i:04d}.jpg", quality=95)

    print(f"Generated synthetic dataset at {dataset_dir} (train={train_count}, val={val_count})")
    return dataset_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare paired dataset for pix2pix.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--synthetic", action="store_true", help="Generate offline synthetic dataset.")
    parser.add_argument("--train-count", type=int, default=80)
    parser.add_argument("--val-count", type=int, default=16)
    args = parser.parse_args()

    if args.synthetic:
        generate_synthetic(args.data_dir, args.train_count, args.val_count)
    else:
        download_facades(args.data_dir)


if __name__ == "__main__":
    main()
