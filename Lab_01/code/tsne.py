"""Dense symmetric t-SNE objective for a clip-level embedding."""
import torch
from torch import nn


def high_dimensional_affinities(features, perplexity):
    distances = torch.cdist(features, features).square()
    diagonal = torch.eye(len(features), device=features.device, dtype=torch.bool)
    distances = distances.masked_fill(diagonal, float("inf"))
    log_perplexity = torch.log(features.new_tensor(perplexity))
    low = torch.zeros_like(distances[:, :1])
    high = torch.full_like(low, 1e6)
    for _ in range(50):
        beta = (low + high) / 2
        probabilities = torch.softmax(-beta * distances, dim=1)
        entropy = -(probabilities * probabilities.clamp_min(1e-20).log()).sum(1, keepdim=True)
        low = torch.where(entropy > log_perplexity, beta, low)
        high = torch.where(entropy > log_perplexity, high, beta)
    symmetric = probabilities + probabilities.T
    return symmetric / symmetric.sum()


class TSNE(nn.Module):
    def __init__(self, n_points):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(n_points, 2) * 1e-4)

    def forward(self, affinities, exaggeration=1.0):
        y = self.embedding
        square_norm = y.square().sum(1)
        distances = (square_norm[:, None] + square_norm[None, :] - 2 * (y @ y.T)).clamp_min(0)
        diagonal = torch.eye(len(y), dtype=torch.bool, device=y.device)
        similarities = (1 + distances).reciprocal().masked_fill(diagonal, 0)
        log_p = affinities.clamp_min(1e-20).log()
        log_weights = similarities.clamp_min(1e-20).log()
        return (affinities * (log_p - exaggeration * log_weights)).sum() + similarities.sum().log()
