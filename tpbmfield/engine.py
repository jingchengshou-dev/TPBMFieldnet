"""Shared full-volume forward pass for training, evaluation and benchmarking."""
import torch
from .data import features
from .objective import objective


def forward(model, batch, device, cfg):
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    x, mu = features(b['labels'], b['props'], b['geom'])
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                        enabled=cfg['amp'] and device.type == 'cuda'):
        out = model(x)
    return objective(out, mu, b['roi'], b['phi'], cfg['scale'], cfg['weights'])


def scaler_for(device, cfg):
    enabled = device.type == 'cuda' and cfg['amp']
    if hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=enabled, init_scale=256.)
    return torch.cuda.amp.GradScaler(enabled=enabled, init_scale=256.)


def step(model, optimizer, scaler, cfg):
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
    if not scaler.is_enabled() and not torch.isfinite(norm):
        raise FloatingPointError('nonfinite gradients')
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return norm
