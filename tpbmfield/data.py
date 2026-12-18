"""Manifest I/O and world-coordinate source conditioning. No patient identifiers."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def records(manifest):
    rows = [json.loads(line) for line in Path(manifest).read_text(encoding='utf-8-sig').splitlines()
            if line.strip()]
    seen, owners = set(), {}
    for r in rows:
        split = r['split']
        if split not in ('train', 'dev'):
            raise ValueError("Only training and internal development sets are supported")
        key = (r['subject'], r['id'])
        if key in seen:
            raise ValueError("Duplicate sample")
        seen.add(key)
        for kind, ident in [('subject', r['subject']), ('head', str((Path(manifest).parent/r['head']).resolve())),
                            ('field', str((Path(manifest).parent/r['field']).resolve())),
                            ('family', r.get('family')), ('person', r.get('person'))]:
            if ident not in (None, '', 'unknown') and owners.setdefault((kind, ident), split) != split:
                raise ValueError(f"Split leakage: {kind}")
    return rows


@lru_cache(maxsize=2)
def head(path):
    with np.load(path, allow_pickle=False) as a:
        lab, prop, aff = a['labels'], a['props'].astype('f4'), a['affine_mm'].astype('f8')
        masks = {k[4:]: a[k].astype(bool) for k in a.files if k.startswith('roi_')}
    if lab.ndim != 3 or lab.dtype.kind not in 'iu' or lab.min() < 0 or lab.max() >= len(prop):
        raise ValueError('Invalid label map')
    if not (aff.shape == (4,4) and np.isfinite(aff).all() and np.allclose(aff[3], [0,0,0,1])
            and np.allclose(aff[:3,:3].T @ aff[:3,:3], np.eye(3), atol=1e-5)):
        raise ValueError('Expected orthonormal 1 mm voxel-centre affine in RAS mm')
    p = prop[np.unique(lab[lab > 0])]
    if (not p.size or p.shape[1] != 4 or not np.isfinite(p).all() or np.any(p[:,:2]<0)
            or np.any(np.abs(p[:,2])>1) or np.any(p[:,3]<=0)):
        raise ValueError('Invalid optical material table')
    prop[0] = (0, 0, 0, 1)
    return lab, prop, aff, masks


def geometry(r, aff):
    direction = np.asarray(r['direction'], dtype='f8')
    centre = np.asarray(r['position_mm'], dtype='f8')
    radius = float(r['radius_mm'])
    if (centre.shape != (3,) or direction.shape != (3,) or not np.isfinite(centre).all()
            or not np.isclose(np.linalg.norm(direction), 1, atol=1e-6)
            or not 0 < radius <= 50 or float(r['wavelength_nm']) != 810
            or not 0 < float(r.get('power_w',1)) < float('inf')
            or r.get('source_type', 'disk') != 'disk'):
        raise ValueError('Invalid source or unsupported spectrum')
    rot = aff[:3,:3].T
    return np.r_[rot @ (centre-aff[:3,3]), rot @ direction, radius].astype('f4')


def features(labels, props, geom):
    """Create features on the target device, avoiding a dense XYZ coordinate tensor."""
    n, sx, sy, sz = labels.shape
    typ = torch.float32
    x = torch.empty((n, 11, sx, sy, sz), device=labels.device, dtype=typ)
    x[:,0] = labels.ne(0)
    idx = labels.long()
    ii = torch.arange(n, device=x.device)[:,None,None,None]
    def material(k):
        return props[:,:,k][ii, idx]
    mu = material(0)
    g = material(2)
    x[:,1] = torch.log1p(100*mu) / 4
    x[:,2] = torch.log1p(material(1)*(1-g)) / 2
    x[:,3] = g
    x[:,4] = (material(3)-1)*2
    v = geom[:,:,None,None,None]
    axial = torch.zeros_like(mu)
    square = torch.zeros_like(mu)
    for i, dim in enumerate((sx,sy,sz)):
        d = [1,1,1,1]
        d[1+i] = dim
        delta = torch.arange(dim, device=x.device, dtype=typ).view(d) - v[:,i]
        axial.add_(delta*v[:,3+i])
        square.add_(delta.square())
        x[:,8+i] = v[:,3+i]
    rho = (square - axial.square()).clamp_min_(0).sqrt_()
    x[:,5] = (axial/100).clamp(-2, 2)
    x[:,6] = (rho/100).clamp(0, 3)
    x[:,7] = torch.sigmoid((v[:,6]-rho)/0.75) * torch.exp(-axial.abs()/20)
    return x, mu[:,None]


class Volumes(Dataset):
    def __init__(self, manifest, split='train'):
        self.base = Path(manifest).resolve().parent
        self.items = [r for r in records(manifest) if r['split'] == split]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        lab, props, aff, masks = head(self.base/r['head'])
        roi = masks[r['target']]
        phi = np.load(self.base/r['field'], allow_pickle=False)
        if (phi.shape != lab.shape or not np.isfinite(phi).all() or phi.min()<0
                or roi.shape != lab.shape or not roi.any() or (props[lab[roi],0] <= 0).any()):
            raise ValueError('Invalid field or ROI')
        if float(r['power_w']) != 1:
            raise ValueError('Training fields must be normalized per emitted watt')
        return dict(labels=lab, props=props, geom=geometry(r, aff), roi=roi[None], phi=phi[None].astype('f4',copy=False))
