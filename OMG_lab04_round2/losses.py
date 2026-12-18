import torch
from torch.nn import functional as F

def ccc_loss(y,t):
    a,b=y-y.mean(0),t-t.mean(0)
    denom=a.square().mean(0)+b.square().mean(0)+(y.mean(0)-t.mean(0)).square()
    return 1-(2*(a*b).mean(0)/denom.clamp_min(1e-8)).mean()

def objective(pred,target,scale,kind):
    # CCC is evaluated on the two original axes. Normalize MSE by training-only variances.
    ccc=ccc_loss(pred,target)
    if kind=='ccc':return ccc
    if kind=='joint':return ccc+.5*F.mse_loss(pred/scale,target/scale)
    raise ValueError(kind)
