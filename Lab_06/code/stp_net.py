import torch
from torch import nn


class STPNet(nn.Module):
    """Keep the time dimension and reduce frequency with convolution strides."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Conv2d(1, 16, 3, stride=(2, 1), padding=1),
            nn.Conv2d(16, 32, 3, stride=(2, 1), padding=1),
            nn.Conv2d(32, 64, 3, stride=(2, 1), padding=1),
        ])
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.15), nn.Linear(64, 2))

    def forward(self, data, lengths):
        positions = torch.arange(data.shape[-1], device=data.device)
        mask = (positions[None] < lengths[:, None])
        temporal_mask = mask[:, None, None, :]
        features = data.masked_fill(~temporal_mask, 0)
        for block in self.blocks:
            features = block(features).relu().masked_fill(~temporal_mask, 0)
        features = features.float().mean(dim=2)
        valid = mask[:, None, :]
        count = lengths[:, None].float()
        mean = features.sum(dim=2) / count
        variance = ((features - mean[:, :, None]).square() * valid).sum(dim=2) / count
        return self.head(torch.cat((mean, variance), dim=1))
