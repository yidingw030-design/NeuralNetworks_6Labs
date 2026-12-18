from torchvision.models import resnet18
from torch import nn


def build_model():
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model
