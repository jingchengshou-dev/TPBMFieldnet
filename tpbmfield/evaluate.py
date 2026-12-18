"""Per-head held-out field, ROI and energy metrics for internal development only."""
import argparse
import json
import hashlib
from pathlib import Path
from statistics import fmean
import torch
from torch.utils.data import DataLoader
from .data import Volumes,features
from .model import FieldNet,physical


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('weights',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    w=torch.load(a.weights,map_location='cpu',weights_only=True)
    if hashlib.sha256(a.manifest.read_bytes()).hexdigest()!=w['manifest']:
        raise ValueError('Use the original split manifest from this training run')
    ds=Volumes(a.manifest,'dev')
    if not len(ds):
        raise ValueError('No held-out development heads')
    c=w['config']
    model=FieldNet(c['widths'])
    model.load_state_dict(w['model'])
    model.to(a.device).eval()
    items=[]
    scale=c['scale']
    for r,batch in zip(ds.items,DataLoader(ds,batch_size=1)):
        b={k:v.to(a.device) for k,v in batch.items()}
        x,mu=features(b['labels'],b['props'],b['geom'])
        z=model(x)
        if not torch.isfinite(z).all() or (z>=24).any():
            raise FloatingPointError('Nonfinite or clipped output')
        valid=mu>0
        phi=b['phi']
        yp=physical(z,scale)
        target=phi[valid]
        predicted=yp[valid]
        diff=predicted-target
        wref=float((phi*mu).sum(dtype=torch.float64)*1e-6)
        what=float((yp*mu).sum(dtype=torch.float64)*1e-6)
        roi=b['roi'] & valid
        f=float(phi[roi].mean())
        fhat=float(yp[roi].mean())
        if f<=0 or wref<=0:
            raise ValueError('Nonpositive ground truth')
        items.append(dict(subject=r['subject'],id=r['id'],target=r['target'],
            log_mae=float((z[valid]-torch.log1p(target/scale)).abs().mean()),
            nrmse=float(torch.linalg.vector_norm(diff)/torch.linalg.vector_norm(target)),
            roi_abs_pct=100*abs(fhat/f-1),roi_signed_pct=100*(fhat/f-1),
            absorbed_abs_W=abs(what-wref),absorbed_rel_pct=100*abs(what/wref-1),
            energy_violations=int(not 0<what<=1.005),F=f,F_pred=fhat))
    keys=['log_mae','nrmse','roi_abs_pct','roi_signed_pct','absorbed_abs_W','absorbed_rel_pct','energy_violations']
    def means(rows):
        return {k:fmean(r[k] for r in rows) for k in keys}
    individuals=[]
    for s,t in sorted({(r['subject'],r['target']) for r in items}):
        group=[r for r in items if r['subject']==s and r['target']==t]
        individuals.append(dict(subject=s,target=t,n=len(group),**means(group)))
    results={t:means([r for r in individuals if r['target']==t]) for t in sorted({r['target'] for r in items})}
    with a.output.open('x',encoding='utf8') as f:
        json.dump(dict(split='dev',by_target=results,by_head_target=individuals,poses=items),
                  f,indent=2,allow_nan=False)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
