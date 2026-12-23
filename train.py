"""Train a pix2pix Conditional GAN (U-Net Generator + 70x70 PatchGAN Discriminator).

Example (full paper defaults on GPU):
    python train.py --data-dir data/facades --direction BtoA --epochs 100

Example (faster CPU training run):
    python train.py --data-dir data/facades --direction BtoA --image-size 128 --base-channels 32 --batch-size 4 --epochs 20
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import PairedImageDataset, compute_psnr, save_comparison_grid
from models import Pix2PixLoss, build_models


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def plot_training_curves(history: list[dict[str, float]], output_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    d_losses = [row["d_loss"] for row in history]
    g_gan = [row["g_gan_loss"] for row in history]
    g_l1 = [row["g_l1_loss"] for row in history]
    val_l1 = [row["val_l1"] for row in history]
    val_psnr = [row["val_psnr"] for row in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(epochs, d_losses, label="D Loss (cGAN)", linewidth=2)
    axes[0].plot(epochs, g_gan, label="G Loss (cGAN)", linewidth=2)
    axes[0].set_title("Adversarial Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, g_l1, label="Train L1 (weighted)", linewidth=2, color="#d97706")
    axes[1].plot(epochs, [v * 100.0 for v in val_l1], label="Val L1 (x100)", linewidth=2, color="#2563eb")
    axes[1].set_title("Reconstruction Loss (L1)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("L1 Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, val_psnr, label="Val PSNR (dB)", linewidth=2, color="#16a34a")
    axes[2].set_title("Validation PSNR")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("dB (higher is better)")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_csv(history: list[dict[str, float]], output_path: Path) -> None:
    fieldnames = ["epoch", "d_loss", "g_total_loss", "g_gan_loss", "g_l1_loss", "val_l1", "val_psnr", "epoch_sec"]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def evaluate(
    generator: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator.eval()
    l1_values: list[float] = []
    psnr_values: list[float] = []
    sample_src = sample_fake = sample_tgt = None

    with torch.no_grad():
        for src, tgt, _ in val_loader:
            src = src.to(device)
            tgt = tgt.to(device)
            fake = generator(src)
            l1_values.append(float(torch.nn.functional.l1_loss(fake, tgt).item()))
            psnr_values.append(compute_psnr(fake, tgt))
            if sample_src is None:
                sample_src, sample_fake, sample_tgt = src.cpu(), fake.cpu(), tgt.cpu()

    generator.train()
    assert sample_src is not None and sample_fake is not None and sample_tgt is not None
    return (
        float(np.mean(l1_values)),
        float(np.mean(psnr_values)),
        sample_src,
        sample_fake,
        sample_tgt,
    )


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer, epochs: int, decay_start: int
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if epoch < decay_start:
            return 1.0
        remaining = max(1, epochs - decay_start)
        return max(0.0, 1.0 - (epoch - decay_start) / float(remaining))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pix2pix cGAN.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/facades"))
    parser.add_argument("--direction", choices=("AtoB", "BtoA"), default="BtoA")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--norm", choices=("batch", "instance"), default="batch")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda-l1", type=float, default=100.0)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = args.output_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = PairedImageDataset(
        args.data_dir / "train",
        image_size=args.image_size,
        direction=args.direction,
        augment=True,
        max_samples=args.max_train_samples,
    )
    val_dataset = PairedImageDataset(
        args.data_dir / "val",
        image_size=args.image_size,
        direction=args.direction,
        augment=False,
        max_samples=args.max_val_samples,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=len(train_dataset) > args.batch_size and args.norm == "batch" and len(train_dataset) % args.batch_size == 1,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=min(4, len(val_dataset)),
        shuffle=False,
        num_workers=args.num_workers,
    )

    generator, discriminator = build_models(
        image_size=args.image_size,
        base_channels=args.base_channels,
        norm_type=args.norm,
        device=device,
    )
    criterion = Pix2PixLoss(lambda_l1=args.lambda_l1)

    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    decay_start = max(1, args.epochs // 2)
    sched_g = build_lr_scheduler(opt_g, args.epochs, decay_start)
    sched_d = build_lr_scheduler(opt_d, args.epochs, decay_start)

    g_params = sum(p.numel() for p in generator.parameters())
    d_params = sum(p.numel() for p in discriminator.parameters())
    print(f"Device: {device}")
    print(f"Dataset: {args.data_dir} ({args.direction}) | train={len(train_dataset)} | val={len(val_dataset)}")
    print(f"Image size: {args.image_size}x{args.image_size} | base_channels={args.base_channels} | norm={args.norm}")
    print(f"Parameters: Generator={g_params:,} | Discriminator={d_params:,}")

    history: list[dict[str, float]] = []
    start_all = time.perf_counter()

    # Save a fixed initial baseline grid before training
    init_l1, init_psnr, s_src, s_fake, s_tgt = evaluate(generator, val_loader, device)
    save_comparison_grid(
        s_src,
        s_fake,
        s_tgt,
        samples_dir / "epoch_000.png",
        title=f"pix2pix ({args.direction}) - Before Training | Val L1={init_l1:.4f} | PSNR={init_psnr:.2f} dB",
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        generator.train()
        discriminator.train()

        d_losses: list[float] = []
        g_totals: list[float] = []
        g_gans: list[float] = []
        g_l1s: list[float] = []

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d}/{args.epochs:03d}", leave=False)
        for src, tgt, _ in pbar:
            src = src.to(device)
            tgt = tgt.to(device)

            # 1. Update Discriminator: maximize log(D(x, y)) + log(1 - D(x, G(x)))
            fake = generator(src)
            opt_d.zero_grad(set_to_none=True)
            pred_real = discriminator(src, tgt)
            pred_fake_detached = discriminator(src, fake.detach())
            loss_d = criterion.discriminator_loss(pred_real, pred_fake_detached)
            loss_d.backward()
            opt_d.step()

            # 2. Update Generator: minimize cGAN loss + lambda * L1(G(x), y)
            opt_g.zero_grad(set_to_none=True)
            pred_fake = discriminator(src, fake)
            loss_g, loss_g_gan, loss_g_l1 = criterion.generator_loss(pred_fake, fake, tgt)
            loss_g.backward()
            opt_g.step()

            d_losses.append(float(loss_d.item()))
            g_totals.append(float(loss_g.item()))
            g_gans.append(float(loss_g_gan.item()))
            g_l1s.append(float(loss_g_l1.item()))
            pbar.set_postfix(D=f"{loss_d.item():.3f}", G=f"{loss_g.item():.2f}", L1=f"{loss_g_l1.item():.2f}")

        sched_g.step()
        sched_d.step()

        val_l1, val_psnr, s_src, s_fake, s_tgt = evaluate(generator, val_loader, device)
        epoch_sec = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "d_loss": round(float(np.mean(d_losses)), 5),
            "g_total_loss": round(float(np.mean(g_totals)), 5),
            "g_gan_loss": round(float(np.mean(g_gans)), 5),
            "g_l1_loss": round(float(np.mean(g_l1s)), 5),
            "val_l1": round(val_l1, 5),
            "val_psnr": round(val_psnr, 3),
            "epoch_sec": round(epoch_sec, 2),
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"D: {row['d_loss']:.4f} | G: {row['g_total_loss']:.2f} "
            f"(GAN: {row['g_gan_loss']:.3f}, L1: {row['g_l1_loss']:.2f}) | "
            f"Val L1: {val_l1:.4f} | Val PSNR: {val_psnr:.2f} dB | {epoch_sec:.1f}s"
        )

        if epoch == 1 or epoch % args.sample_every == 0 or epoch == args.epochs:
            save_comparison_grid(
                s_src,
                s_fake,
                s_tgt,
                samples_dir / f"epoch_{epoch:03d}.png",
                title=(
                    f"pix2pix ({args.direction}) - Epoch {epoch}/{args.epochs} | "
                    f"Val L1={val_l1:.4f} | PSNR={val_psnr:.2f} dB"
                ),
            )

    total_sec = time.perf_counter() - start_all

    # Save final weights and training config metadata
    checkpoint = {
        "config": {
            "data_dir": str(args.data_dir),
            "direction": args.direction,
            "image_size": args.image_size,
            "base_channels": args.base_channels,
            "norm": args.norm,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lambda_l1": args.lambda_l1,
            "seed": args.seed,
        },
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "metrics": {
            "initial_val_l1": round(init_l1, 5),
            "initial_val_psnr": round(init_psnr, 3),
            "final_val_l1": history[-1]["val_l1"],
            "final_val_psnr": history[-1]["val_psnr"],
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "generator_params": g_params,
            "discriminator_params": d_params,
            "total_time_sec": round(total_sec, 2),
        },
    }
    ckpt_path = args.checkpoint_dir / "pix2pix_checkpoint.pt"
    torch.save(checkpoint, ckpt_path)
    torch.save(generator.state_dict(), args.checkpoint_dir / "generator.pt")

    save_csv(history, args.output_dir / "training_log.csv")
    plot_training_curves(history, args.output_dir / "loss_curve.png")
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump({"config": checkpoint["config"], "metrics": checkpoint["metrics"]}, f, indent=2)

    print(f"\nTraining complete in {total_sec:.1f}s.")
    print(f"Checkpoint saved to: {ckpt_path}")
    print(f"Loss curve saved to: {args.output_dir / 'loss_curve.png'}")
    print(
        f"Val L1 improved: {init_l1:.4f} -> {history[-1]['val_l1']:.4f} | "
        f"Val PSNR improved: {init_psnr:.2f} -> {history[-1]['val_psnr']:.2f} dB"
    )


if __name__ == "__main__":
    main()
