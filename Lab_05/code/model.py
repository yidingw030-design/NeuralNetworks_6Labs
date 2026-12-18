from torch import nn


def build_model():
    return nn.Sequential(
        nn.Conv3d(3, 24, (3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2), bias=False),
        nn.BatchNorm3d(24), nn.ReLU(inplace=True),
        nn.MaxPool3d((1, 2, 2)),
        nn.Conv3d(24, 48, 3, stride=(1, 2, 2), padding=1, bias=False),
        nn.BatchNorm3d(48), nn.ReLU(inplace=True),
        nn.Conv3d(48, 96, 3, stride=(2, 2, 2), padding=1, bias=False),
        nn.BatchNorm3d(96), nn.ReLU(inplace=True),
        nn.Conv3d(96, 128, 3, padding=1, bias=False),
        nn.BatchNorm3d(128), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(.15), nn.Linear(128, 2),
    )
