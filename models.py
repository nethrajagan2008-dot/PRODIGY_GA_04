"""pix2pix (Isola et al., 2017) model architectures in PyTorch.

Implements:
- U-Net Generator with encoder-decoder skip connections and decoder dropout
- 70x70 PatchGAN Conditional Discriminator
- Normal(0, 0.02) weight initialization from the original paper
- Combined cGAN + L1 loss helper
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

NormType = Literal["batch", "instance"]


def get_norm_layer(norm_type: NormType = "batch") -> type[nn.Module]:
    """Return a normalization layer constructor."""
    if norm_type == "batch":
        return nn.BatchNorm2d
    if norm_type == "instance":
        return nn.InstanceNorm2d
    raise ValueError(f"Unsupported norm_type: {norm_type!r}. Choose 'batch' or 'instance'.")


def init_weights(module: nn.Module, gain: float = 0.02) -> None:
    """Initialize Conv and BatchNorm weights with N(0, 0.02) per pix2pix paper."""
    class_name = module.__class__.__name__
    if hasattr(module, "weight") and (
        "Conv" in class_name or "Linear" in class_name
    ):
        nn.init.normal_(module.weight.data, mean=0.0, std=gain)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif "BatchNorm2d" in class_name:
        nn.init.normal_(module.weight.data, mean=1.0, std=gain)
        nn.init.constant_(module.bias.data, 0.0)


class UNetSkipConnectionBlock(nn.Module):
    """Recursive U-Net block with a skip connection between encoder and decoder."""

    def __init__(
        self,
        outer_nc: int,
        inner_nc: int,
        input_nc: int | None = None,
        submodule: UNetSkipConnectionBlock | None = None,
        outermost: bool = False,
        innermost: bool = False,
        norm_layer: type[nn.Module] = nn.BatchNorm2d,
        use_dropout: bool = False,
    ) -> None:
        super().__init__()
        self.outermost = outermost
        if input_nc is None:
            input_nc = outer_nc

        use_bias = norm_layer is nn.InstanceNorm2d

        downconv = nn.Conv2d(
            input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
        )
        downrelu = nn.LeakyReLU(0.2, inplace=True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(inplace=True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1
            )
            layers = [downconv, submodule, uprelu, upconv, nn.Tanh()]
        elif innermost:
            upconv = nn.ConvTranspose2d(
                inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
            )
            # No norm on the 1x1 bottleneck output so batch_size=1 works safely.
            layers = [downrelu, downconv, uprelu, upconv, upnorm]
        else:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias
            )
            layers = [downrelu, downconv, downnorm, submodule, uprelu, upconv, upnorm]
            if use_dropout:
                layers.append(nn.Dropout(0.5))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.outermost:
            return self.model(x)
        return torch.cat([x, self.model(x)], dim=1)


class UNetGenerator(nn.Module):
    """U-Net Generator supporting power-of-two image sizes (e.g. 64, 128, 256, 512)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        image_size: int = 256,
        base_channels: int = 64,
        norm_type: NormType = "batch",
        use_dropout: bool = True,
    ) -> None:
        super().__init__()
        if image_size < 64 or (image_size & (image_size - 1)) != 0:
            raise ValueError(
                f"image_size must be a power of 2 >= 64 (got {image_size})."
            )
        num_downs = int(math.log2(image_size))
        norm_layer = get_norm_layer(norm_type)

        # Bottleneck (innermost) block: reduces 2x2 -> 1x1 -> 2x2.
        unet_block = UNetSkipConnectionBlock(
            base_channels * 8,
            base_channels * 8,
            submodule=None,
            norm_layer=norm_layer,
            innermost=True,
        )

        # Intermediate 8x-channel blocks with dropout (matches paper's 50% dropout).
        for _ in range(num_downs - 5):
            unet_block = UNetSkipConnectionBlock(
                base_channels * 8,
                base_channels * 8,
                submodule=unet_block,
                norm_layer=norm_layer,
                use_dropout=use_dropout,
            )

        # Gradual upsampling/downsampling blocks: 8x -> 4x -> 2x -> 1x.
        unet_block = UNetSkipConnectionBlock(
            base_channels * 4, base_channels * 8, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UNetSkipConnectionBlock(
            base_channels * 2, base_channels * 4, submodule=unet_block, norm_layer=norm_layer
        )
        unet_block = UNetSkipConnectionBlock(
            base_channels, base_channels * 2, submodule=unet_block, norm_layer=norm_layer
        )

        # Outermost block with Tanh output in [-1, 1].
        self.model = UNetSkipConnectionBlock(
            out_channels,
            base_channels,
            input_nc=in_channels,
            submodule=unet_block,
            outermost=True,
            norm_layer=norm_layer,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN conditional discriminator D(x, y).

    Takes the channel-wise concatenation of the condition image x and target/fake
    image y, and outputs a 2D map of logits judging each overlapping patch.
    """

    def __init__(
        self,
        in_channels: int = 6,
        base_channels: int = 64,
        n_layers: int = 3,
        norm_type: NormType = "batch",
    ) -> None:
        super().__init__()
        norm_layer = get_norm_layer(norm_type)
        use_bias = norm_layer is nn.InstanceNorm2d

        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        nf_mult = 1
        nf_mult_prev = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers.extend(
                [
                    nn.Conv2d(
                        base_channels * nf_mult_prev,
                        base_channels * nf_mult,
                        kernel_size=4,
                        stride=2,
                        padding=1,
                        bias=use_bias,
                    ),
                    norm_layer(base_channels * nf_mult),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        layers.extend(
            [
                nn.Conv2d(
                    base_channels * nf_mult_prev,
                    base_channels * nf_mult,
                    kernel_size=4,
                    stride=1,
                    padding=1,
                    bias=use_bias,
                ),
                norm_layer(base_channels * nf_mult),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(
                    base_channels * nf_mult,
                    1,
                    kernel_size=4,
                    stride=1,
                    padding=1,
                ),
            ]
        )

        self.model = nn.Sequential(*layers)

    def forward(self, condition: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([condition, target], dim=1)
        return self.model(pair)


class Pix2PixLoss:
    """Combined conditional adversarial (BCEWithLogits) + L1 reconstruction loss."""

    def __init__(self, lambda_l1: float = 100.0) -> None:
        self.adv_loss = nn.BCEWithLogitsLoss()
        self.l1_loss = nn.L1Loss()
        self.lambda_l1 = lambda_l1

    def discriminator_loss(
        self, pred_real: torch.Tensor, pred_fake: torch.Tensor
    ) -> torch.Tensor:
        real_labels = torch.ones_like(pred_real)
        fake_labels = torch.zeros_like(pred_fake)
        loss_real = self.adv_loss(pred_real, real_labels)
        loss_fake = self.adv_loss(pred_fake, fake_labels)
        return 0.5 * (loss_real + loss_fake)

    def generator_loss(
        self,
        pred_fake: torch.Tensor,
        fake_target: torch.Tensor,
        real_target: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        real_labels = torch.ones_like(pred_fake)
        loss_gan = self.adv_loss(pred_fake, real_labels)
        loss_l1 = self.l1_loss(fake_target, real_target) * self.lambda_l1
        return loss_gan + loss_l1, loss_gan, loss_l1


def build_models(
    image_size: int = 256,
    base_channels: int = 64,
    norm_type: NormType = "batch",
    device: torch.device | str = "cpu",
) -> tuple[UNetGenerator, PatchGANDiscriminator]:
    """Instantiate and weight-initialize Generator and Discriminator."""
    generator = UNetGenerator(
        in_channels=3,
        out_channels=3,
        image_size=image_size,
        base_channels=base_channels,
        norm_type=norm_type,
        use_dropout=True,
    ).to(device)
    discriminator = PatchGANDiscriminator(
        in_channels=6,
        base_channels=base_channels,
        n_layers=3,
        norm_type=norm_type,
    ).to(device)
    generator.apply(init_weights)
    discriminator.apply(init_weights)
    return generator, discriminator
