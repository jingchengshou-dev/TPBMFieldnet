"""3D residual encoder-decoder. Tensor layout N,C,X,Y,Z throughout."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Residual(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.path = nn.Sequential(
            nn.GroupNorm(min(8, width), width), nn.SiLU(),
            nn.Conv3d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(min(8, width), width), nn.SiLU(),
            nn.Conv3d(width, width, 3, padding=1, bias=False))

    def forward(self, x):
        return x + self.path(x)


class Decode(nn.Module):
    def __init__(self, high, low):
        super().__init__()
        self.project = nn.Conv3d(high, low, 1, bias=False)
        self.refine = Residual(low)

    def forward(self, x, lateral):
        x = F.interpolate(self.project(x), size=lateral.shape[2:],
                          mode='trilinear', align_corners=False)
        return self.refine(x + lateral)


class FieldNet(nn.Module):
    """Predict log(1+Phi/scale) in tissue, without an ROI input."""
    def __init__(self, widths=(8, 16, 32, 64, 128, 192), checkpointing=False):
        super().__init__()
        if len(widths) != 6 or any(w < 8 or w % 8 for w in widths):
            raise ValueError("Expected six positive multiples of eight")
        self.checkpointing = checkpointing
        self.stem = nn.Sequential(nn.Conv3d(11, widths[0], 3, padding=1, bias=False),
                                  Residual(widths[0]))
        self.down = nn.ModuleList(nn.Sequential(
            nn.Conv3d(a, b, 3, stride=2, padding=1, bias=False), Residual(b))
            for a, b in zip(widths, widths[1:]))
        self.context = nn.Sequential(Residual(widths[-1], 2), Residual(widths[-1], 4))
        self.up = nn.ModuleList(Decode(widths[i], widths[i-1]) for i in range(5, 0, -1))
        self.readout = nn.Sequential(nn.GroupNorm(4, widths[0]), nn.SiLU(),
                                     nn.Conv3d(widths[0], 1, 1))

    def _call(self, block, *args):
        if self.training and self.checkpointing and torch.is_grad_enabled():
            return checkpoint(block, *args, use_reentrant=False)
        return block(*args)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 11:
            raise ValueError("Expected [N, 11, X, Y, Z]")
        levels = [self._call(self.stem, x)]
        for block in self.down:
            levels.append(self._call(block, levels[-1]))
        y = self._call(self.context, levels.pop())
        for block in self.up:
            y = self._call(block, y, levels.pop())
        return F.softplus(self.readout(y).float()) * x[:, 0:1]


def physical(log_field, scale=1e-3):
    # The fp32 cap prevents overflow during optimization. Report clipping separately.
    return float(scale) * torch.expm1(log_field.float().clamp(0, 24))
