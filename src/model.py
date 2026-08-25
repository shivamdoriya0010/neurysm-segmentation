"""
3D U-Net for volumetric aneurysm segmentation.

Architecture:
- Encoder: 4 downsampling blocks (Conv3d -> InstanceNorm3d -> LeakyReLU, x2 per block, then strided conv to downsample)
- Bottleneck: deepest feature representation
- Decoder: 4 upsampling blocks (ConvTranspose3d to upsample, concat skip connection, then conv block)
- Final 1x1x1 conv to produce per-voxel class logits

Uses InstanceNorm3d instead of BatchNorm3d because patch-based 3D training typically uses very
small batch sizes (1-4), where batch statistics are unreliable. Instance norm normalizes per-sample,
per-channel, which is standard practice in 3D medical image segmentation (e.g. nnU-Net, MONAI defaults).
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two consecutive (Conv3d -> InstanceNorm3d -> LeakyReLU) layers."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """ConvBlock followed by strided-conv downsampling. Returns (skip_features, downsampled)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv_block = ConvBlock(in_channels, out_channels)
        self.downsample = nn.Conv3d(out_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor):
        skip = self.conv_block(x)
        down = self.downsample(skip)
        return skip, down


class UpBlock(nn.Module):
    """Transposed-conv upsampling, concat skip connection, then ConvBlock."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv_block = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        # Handle any off-by-one spatial mismatch between upsampled x and skip
        # (can happen if input patch dims aren't perfectly divisible by 16).
        if x.shape[2:] != skip.shape[2:]:
            x = _center_crop_or_pad(x, skip.shape[2:])
        x = torch.cat([x, skip], dim=1)
        return self.conv_block(x)


def _center_crop_or_pad(x: torch.Tensor, target_shape) -> torch.Tensor:
    """Center-crop or zero-pad x's spatial dims (D, H, W) to match target_shape."""
    diffs = [t - s for t, s in zip(target_shape, x.shape[2:])]
    pad = []
    for d in reversed(diffs):  # F.pad expects reversed order (last dim first)
        if d >= 0:
            pad.extend([d // 2, d - d // 2])
        else:
            pad.extend([0, 0])
    x = nn.functional.pad(x, pad)
    # If any dim was larger than target (negative diff), crop it
    slices = [slice(None), slice(None)]
    for s, t in zip(x.shape[2:], target_shape):
        start = max((s - t) // 2, 0)
        slices.append(slice(start, start + t))
    return x[tuple(slices)]


class UNet3D(nn.Module):
    """
    3D U-Net for binary voxel-wise segmentation.

    Args:
        in_channels: number of input channels (1 for single-modality TOF-MRA).
        out_channels: number of output classes (1 for binary foreground/background logit).
        base_filters: number of filters in the first encoder block; doubles at each depth level.
        depth: number of downsampling levels (4 is standard for 3D U-Net).

    Input/output shape: (B, in_channels, D, H, W) -> (B, out_channels, D, H, W)
    Spatial dims (D, H, W) should ideally be divisible by 2^depth to avoid crop/pad artifacts.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_filters: int = 16,
        depth: int = 4,
    ):
        super().__init__()
        self.depth = depth

        # Build encoder channel sizes: e.g. base=16 -> [16, 32, 64, 128]
        enc_channels = [base_filters * (2 ** i) for i in range(depth)]

        self.down_blocks = nn.ModuleList()
        prev_ch = in_channels
        for ch in enc_channels:
            self.down_blocks.append(DownBlock(prev_ch, ch))
            prev_ch = ch

        # Bottleneck: one level deeper than the last encoder stage
        bottleneck_ch = base_filters * (2 ** depth)
        self.bottleneck = ConvBlock(prev_ch, bottleneck_ch)

        # Build decoder (mirror of encoder, deepest to shallowest)
        self.up_blocks = nn.ModuleList()
        prev_ch = bottleneck_ch
        for ch in reversed(enc_channels):
            self.up_blocks.append(UpBlock(prev_ch, ch, ch))
            prev_ch = ch

        self.final_conv = nn.Conv3d(prev_ch, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.down_blocks:
            skip, x = down(x)
            skips.append(skip)

        x = self.bottleneck(x)

        for up, skip in zip(self.up_blocks, reversed(skips)):
            x = up(x, skip)

        return self.final_conv(x)  # raw logits — apply sigmoid outside (loss functions expect logits)


if __name__ == "__main__":
    # Quick shape sanity check with dummy data, no GPU required.
    model = UNet3D(in_channels=1, out_channels=1, base_filters=16, depth=4)
    dummy_input = torch.randn(1, 1, 64, 64, 64)  # (batch, channels, D, H, W)
    output = model(dummy_input)
    print(f"Input shape:  {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (1, 1, 64, 64, 64), "Output shape mismatch!"
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {num_params:,}")
    print("Shape check passed.")