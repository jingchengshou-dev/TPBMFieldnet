"""Export the full native-grid fluence-rate field and derived absorption."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .model import FieldNet, physical
from .data import head, geometry, features


@torch.inference_mode()
def predict(weights, volume, source, output, device='cpu'):
    payload = torch.load(weights, map_location='cpu', weights_only=True)
    cfg = payload['config']
    model = FieldNet(cfg['widths'])
    model.load_state_dict(payload['model'])
    model.to(device).eval()
    lab, props, aff, _ = head(Path(volume))
    geo = geometry(source, aff)
    x, mu = features(*[torch.from_numpy(a[None]).to(device) for a in (lab,props,geo)])
    log_phi = model(x)
    if not torch.isfinite(log_phi).all() or (log_phi >= 24).any():
        raise FloatingPointError("Out-of-range field, refusing export")
    y = physical(log_phi, cfg['scale'])[0,0].cpu().numpy()
    mua = mu[0,0].cpu().numpy()
    valid = (lab > 0) & (mua > 0)
    q = y*mua*1000
    # Air and nonabsorbing voxels have no supervised flux target.
    y[~valid] = 0
    q[~valid] = 0
    path = Path(output)
    with path.open('xb') as f:
        np.savez_compressed(f,fluence_rate_per_w=y, absorption_per_w=q,
            valid_mask=valid,affine_mm=aff,axes='XYZ',fluence_units='(W/m^2)/W',
            absorption_units='(W/m^3)/W',wavelength_nm=810,
            position_mm=source['position_mm'],direction=source['direction'],
            radius_mm=source['radius_mm'],power_reference_w=1.)
    return float(q.sum(dtype='f8')*1e-9)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('weights','head','source','output'):
        p.add_argument(key)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    w = predict(a.weights,a.head,json.loads(Path(a.source).read_text(encoding='utf8')),a.output,a.device)
    print(json.dumps(dict(absorbed_per_emitted_watt=w, energy_warning=not 0<w<=1.005)))


if __name__ == '__main__':
    main()
