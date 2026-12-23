"""Run inference with a trained pix2pix generator checkpoint.

Supports:
- Paired evaluation folders (saves [Input | Generated | Target] strips + summary grid + PSNR/L1)
- Single standalone input image translation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import (
    PairedImageDataset,
    compute_psnr,
    pil_to_tensor,
    save_comparison_grid,
    tensor_to_pil,
)
from models import UNetGenerator


def load_generator(checkpoint_path: Path, device: torch.device) -> tuple[UNetGenerator, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    generator = UNetGenerator(
        in_channels=3,
        out_channels=3,
        image_size=cfg["image_size"],
        base_channels=cfg["base_channels"],
        norm_type=cfg["norm"],
        use_dropout=True,
    ).to(device)
    generator.load_state_dict(ckpt["generator_state_dict"])
    generator.eval()
    return generator, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with trained pix2pix model.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/pix2pix_checkpoint.pt"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/facades/val"))
    parser.add_argument("--input-image", type=Path, default=None, help="Translate a single condition image.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/inference"))
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--direction", choices=("AtoB", "BtoA"), default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    generator, cfg = load_generator(args.checkpoint, device)
    direction = args.direction or cfg["direction"]
    image_size = cfg["image_size"]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.input_image is not None:
        img = Image.open(args.input_image).convert("RGB").resize(
            (image_size, image_size), Image.Resampling.BICUBIC
        )
        src = pil_to_tensor(img).unsqueeze(0).to(device)
        with torch.no_grad():
            fake = generator(src).cpu()[0]
        out_path = args.output_dir / f"{args.input_image.stem}_translated.png"
        tensor_to_pil(fake).save(out_path)
        print(f"Saved translated image: {out_path}")
        return

    dataset = PairedImageDataset(
        args.input_dir,
        image_size=image_size,
        direction=direction,
        augment=False,
        max_samples=args.num_samples,
    )
    loader = DataLoader(dataset, batch_size=min(4, len(dataset)), shuffle=False)

    all_src: list[torch.Tensor] = []
    all_fake: list[torch.Tensor] = []
    all_tgt: list[torch.Tensor] = []
    l1_scores: list[float] = []
    psnr_scores: list[float] = []

    with torch.no_grad():
        for src, tgt, names in loader:
            src_dev = src.to(device)
            fake = generator(src_dev).cpu()
            l1_scores.append(float(torch.nn.functional.l1_loss(fake, tgt).item()))
            psnr_scores.append(compute_psnr(fake, tgt))

            all_src.append(src)
            all_fake.append(fake)
            all_tgt.append(tgt)

            for i, name in enumerate(names):
                strip_path = args.output_dir / f"{Path(name).stem}_comparison.png"
                save_comparison_grid(
                    src[i : i + 1],
                    fake[i : i + 1],
                    tgt[i : i + 1],
                    strip_path,
                    title=f"pix2pix ({direction}) - {name}",
                    max_rows=1,
                )

    srcs = torch.cat(all_src, dim=0)
    fakes = torch.cat(all_fake, dim=0)
    tgts = torch.cat(all_tgt, dim=0)
    mean_l1 = sum(l1_scores) / len(l1_scores)
    mean_psnr = sum(psnr_scores) / len(psnr_scores)

    grid_path = args.output_dir / "summary_grid.png"
    save_comparison_grid(
        srcs,
        fakes,
        tgts,
        grid_path,
        title=f"pix2pix Inference ({direction}) | L1={mean_l1:.4f} | PSNR={mean_psnr:.2f} dB",
        max_rows=min(8, len(dataset)),
    )
    print(f"Translated {len(dataset)} images from {args.input_dir}")
    print(f"Mean L1: {mean_l1:.4f} | Mean PSNR: {mean_psnr:.2f} dB")
    print(f"Saved summary grid: {grid_path}")


if __name__ == "__main__":
    main()
