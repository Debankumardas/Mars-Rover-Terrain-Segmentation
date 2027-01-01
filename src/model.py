import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class MarsUNet(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        # ResNet-18 encoder without pretrained weights
        encoder = resnet18(weights=None)

        # Replace RGB input with grayscale input
        encoder.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.enc0 = nn.Sequential(
            encoder.conv1,
            encoder.bn1,
            encoder.relu
        )

        self.pool = encoder.maxpool
        self.enc1 = encoder.layer1
        self.enc2 = encoder.layer2
        self.enc3 = encoder.layer3
        self.enc4 = encoder.layer4

        # U-Net decoder with skip connections
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 64)

        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1)
        )

    def forward(self, x):
        input_size = x.shape[2:]

        # Encoder
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        # Decoder
        d4 = self.dec4(e4, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, e0)

        # Restore original spatial resolution
        out = F.interpolate(
            d1,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        return self.final_conv(out)


if __name__ == "__main__":
    model = MarsUNet(num_classes=4)
    model.eval()

    x = torch.randn(1, 1, 256, 256)

    with torch.no_grad():
        output = model(x)

    print("Architecture: U-Net with ResNet-18 encoder")
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    parameters = sum(p.numel() for p in model.parameters())

    print("Total parameters:", f"{parameters:,}")

    assert output.shape == (1, 4, 256, 256)

    print("Model forward pass successful")
