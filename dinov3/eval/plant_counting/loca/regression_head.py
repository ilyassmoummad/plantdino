import math

from torch import nn


class UpsamplingLayer(nn.Module):

    def __init__(self, in_channels, out_channels, leaky=True):

        super(UpsamplingLayer, self).__init__()

        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU() if leaky else nn.ReLU(),
            nn.UpsamplingBilinear2d(scale_factor=2)
        )

    def forward(self, x):
        return self.layer(x)


class DensityMapRegressor(nn.Module):

    def __init__(self, in_channels, reduction):

        super(DensityMapRegressor, self).__init__()

        if reduction < 1:
            raise ValueError(f"reduction must be positive, got {reduction}")
        # LOCA originally defines x8 and x16 heads. External ViTs in this
        # benchmark also use patches 14 and 32. Upsample to the next power of
        # two, then DinoLOCA resizes to the exact input shape while preserving
        # the density-map integral. The x8/x16 architectures remain unchanged.
        num_upsampling_layers = max(0, math.ceil(math.log2(reduction)))
        channel_schedule = (128, 64, 32, 16, 8, 4)
        if num_upsampling_layers > len(channel_schedule):
            raise ValueError(f"Unsupported reduction {reduction}: too many upsampling stages")
        layers = []
        current_channels = in_channels
        for output_channels in channel_schedule[:num_upsampling_layers]:
            layers.append(UpsamplingLayer(current_channels, output_channels))
            current_channels = output_channels
        layers.extend((nn.Conv2d(current_channels, 1, kernel_size=1), nn.LeakyReLU()))
        self.regressor = nn.Sequential(*layers)

        self.reset_parameters()

    def forward(self, x):
        return self.regressor(x)

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
