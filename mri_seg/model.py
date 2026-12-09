"""Four-level 2D U-Net for single-channel MRI segmentation."""

import torch
from torch import Tensor, nn


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        widths = (32, 64, 128, 256)
        self.encoders = nn.ModuleList(
            conv_block(in_channels, out_channels)
            for in_channels, out_channels in zip((1, *widths[:-1]), widths)
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(256, 512)
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
            for in_channels, out_channels in zip((512, 256, 128, 64), reversed(widths))
        )
        self.decoders = nn.ModuleList(conv_block(2 * width, width) for width in reversed(widths))
        self.head = nn.Conv2d(32, 1, kernel_size=1)

        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, image: Tensor) -> Tensor:
        skips = []
        features = image
        for encoder in self.encoders:
            features = encoder(features)
            skips.append(features)
            features = self.pool(features)

        features = self.bottleneck(features)
        for upsample, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            features = upsample(features)
            features = decoder(torch.cat((features, skip), dim=1))
        return self.head(features)
