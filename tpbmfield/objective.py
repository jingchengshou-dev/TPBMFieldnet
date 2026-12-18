"""Masked volumetric loss with emitting-power normalization."""
import torch
from torch.nn import functional as F
from .model import physical


def average(x, mask):
    return (x*mask).flatten(1).sum(1)/mask.flatten(1).sum(1).clamp_min(1)


def objective(pred, mu, roi, phi, scale=1e-3, weights=(.35,.30,.20,.15)):
    y = torch.log1p(phi/scale)
    mask = mu > 0
    error = F.smooth_l1_loss(pred, y, reduction='none', beta=.5)
    global_loss = average(error, mask)
    # Continuous downweighting of sparse, photon-starved far-field labels.
    lit = average(error, mask * (phi/(phi+scale)))
    out = physical(pred, scale)
    r = average(out, roi & mask)
    ref = average(phi, roi & mask)
    roi_loss = (torch.log1p(r/scale)-torch.log1p(ref/scale)).abs()
    # mm^-1 -> m^-1 and 1 mm^3 -> 1e-9 m^3. Match measured absorbed power.
    w = (out*mu).flatten(1).sum(1)*1e-6
    wref = (phi*mu).flatten(1).sum(1)*1e-6
    energy = (torch.log(w+.001)-torch.log(wref+.001)).abs()
    total = sum(a*b for a,b in zip(weights, (global_loss,lit,roi_loss,energy)))
    with torch.no_grad():
        metrics = dict(loss=total.mean(), log_mae=average((pred-y).abs(),mask).mean(),
                       roi_abs_rel=((r-ref).abs()/ref.clamp_min(1e-8)).mean(),
                       absorbed_abs_W=(w-wref).abs().mean(),
                       clip_count=(pred>=24).sum(), roi_pred=r.mean(), roi_true=ref.mean())
    return total.mean(), metrics
