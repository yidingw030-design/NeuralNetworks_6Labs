"""Optimize the complete embedding with full-batch gradients."""
import torch
from tqdm import trange

from tsne import TSNE, high_dimensional_affinities


def fit(features, *, seed, steps, exaggeration_steps, perplexity, device):
    torch.manual_seed(seed)
    affinities = high_dimensional_affinities(
        torch.as_tensor(features, dtype=torch.float32, device=device), perplexity,
    )
    model = TSNE(len(features)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=100, momentum=0.8)
    history = []
    for step in trange(steps, desc="Exact t-SNE", mininterval=4):
        optimizer.zero_grad(set_to_none=True)
        loss = model(affinities, exaggeration=4.0 if step < exaggeration_steps else 1.0)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            model.embedding.sub_(model.embedding.mean(0))
            history.append(float(model(affinities)))
    return model.embedding.detach().cpu().numpy(), history
