"""Paired image-to-image dataset utilities for pix2pix.

Supports standard side-by-side paired images ([A | B]) such as CMP Facades,
Maps, Cityscapes, and Edges2Shoes without requiring torchvision.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
Direction = Literal["AtoB", "BtoA"]


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL image to a float32 tensor normalized to [-1, 1]."""
    arr = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a CHW tensor in [-1, 1] back to an RGB PIL image."""
    arr = tensor.detach().cpu().clamp(-1.0, 1.0).numpy()
    arr = ((arr + 1.0) * 127.5).round().astype(np.uint8)
    arr = arr.transpose(1, 2, 0)
    return Image.fromarray(arr, mode="RGB")


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    paths = [
        p for p in sorted(directory.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not paths:
        raise RuntimeError(f"No images found in: {directory}")
    return paths


class PairedImageDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Loads side-by-side [A | B] paired images with pix2pix jitter augmentation."""

    def __init__(
        self,
        root_dir: str | Path,
        image_size: int = 256,
        direction: Direction = "BtoA",
        augment: bool = True,
        max_samples: int | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.direction = direction
        self.augment = augment
        self.paths = _list_images(self.root_dir)
        if max_samples is not None:
            self.paths = self.paths[:max_samples]

    def __len__(self) -> int:
        return len(self.paths)

    def _apply_paired_transforms(
        self, img_a: Image.Image, img_b: Image.Image
    ) -> tuple[Image.Image, Image.Image]:
        if self.augment:
            # Standard pix2pix jitter: resize slightly larger, random crop, random h-flip.
            resize_size = int(round(self.image_size * 1.12))
            img_a = img_a.resize((resize_size, resize_size), Image.Resampling.BICUBIC)
            img_b = img_b.resize((resize_size, resize_size), Image.Resampling.BICUBIC)

            max_offset = resize_size - self.image_size
            x = random.randint(0, max_offset)
            y = random.randint(0, max_offset)
            crop_box = (x, y, x + self.image_size, y + self.image_size)
            img_a = img_a.crop(crop_box)
            img_b = img_b.crop(crop_box)

            if random.random() < 0.5:
                img_a = img_a.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                img_b = img_b.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        else:
            img_a = img_a.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            img_b = img_b.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        return img_a, img_b

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        path = self.paths[index]
        pair = Image.open(path).convert("RGB")
        width, height = pair.size
        half_w = width // 2

        left = pair.crop((0, 0, half_w, height))
        right = pair.crop((half_w, 0, half_w * 2, height))

        if self.direction == "AtoB":
            src, tgt = left, right
        elif self.direction == "BtoA":
            src, tgt = right, left
        else:
            raise ValueError(f"Unsupported direction: {self.direction!r}. Use 'AtoB' or 'BtoA'.")

        src, tgt = self._apply_paired_transforms(src, tgt)
        return pil_to_tensor(src), pil_to_tensor(tgt), path.name


def save_comparison_grid(
    inputs: torch.Tensor,
    generated: torch.Tensor,
    targets: torch.Tensor,
    output_path: str | Path,
    title: str | None = None,
    max_rows: int = 4,
) -> Path:
    """Save a labeled [Input | Generated | Ground Truth] visual comparison grid."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    count = min(max_rows, inputs.shape[0])
    sample_h = inputs.shape[2]
    sample_w = inputs.shape[3]
    pad = 8
    header_h = 34 if title is None else 58
    canvas_w = sample_w * 3 + pad * 4
    canvas_h = header_h + count * sample_h + (count + 1) * pad

    canvas = Image.new("RGB", (canvas_w, canvas_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    if title:
        draw.text((pad, 10), title, fill=(240, 240, 245), font=font)

    col_y = header_h - 20
    labels = ["Input (Condition)", "Generated (pix2pix)", "Target (Ground Truth)"]
    for col, label in enumerate(labels):
        x = pad + col * (sample_w + pad)
        draw.text((x + 4, col_y), label, fill=(210, 215, 225), font=font)

    for row in range(count):
        y = header_h + pad + row * (sample_h + pad)
        row_imgs = [
            tensor_to_pil(inputs[row]),
            tensor_to_pil(generated[row]),
            tensor_to_pil(targets[row]),
        ]
        for col, im in enumerate(row_imgs):
            x = pad + col * (sample_w + pad)
            canvas.paste(im, (x, y))

    canvas.save(output_path)
    return output_path


def compute_psnr(generated: torch.Tensor, target: torch.Tensor) -> float:
    """Compute mean PSNR (dB) between tensors normalized in [-1, 1]."""
    gen_01 = (generated.detach().clamp(-1.0, 1.0) + 1.0) * 0.5
    tgt_01 = (target.detach().clamp(-1.0, 1.0) + 1.0) * 0.5
    mse = torch.mean((gen_01 - tgt_01) ** 2, dim=(1, 2, 3)).clamp(min=1e-10)
    psnr = 10.0 * torch.log10(1.0 / mse)
    return float(psnr.mean().item())
