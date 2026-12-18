def ccc_loss(prediction, target):
    """One minus the concordance coefficient, averaged over the two axes."""
    prediction = prediction.float()
    target = target.float()
    p_mean = prediction.mean(dim=0)
    t_mean = target.mean(dim=0)
    p_centered = prediction - p_mean
    t_centered = target - t_mean
    covariance = (p_centered * t_centered).mean(dim=0)
    denominator = p_centered.square().mean(dim=0) + t_centered.square().mean(dim=0)
    denominator = denominator + (p_mean - t_mean).square()
    return 1 - (2 * covariance / denominator.clamp_min(1e-8)).mean()
