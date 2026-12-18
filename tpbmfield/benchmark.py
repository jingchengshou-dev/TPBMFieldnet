"""Short-lived, disposable full-head training benchmark. Does not export weights."""
import argparse
import json
import time
import statistics
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .model import FieldNet
from .data import Volumes
from .engine import forward, scaler_for, step


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('manifest')
    arg.add_argument('--config',default='configs/base.json')
    arg.add_argument('--log',type=Path,required=True)
    arg.add_argument('--steps',type=int,default=8)
    arg.add_argument('--warmup',type=int,default=2)
    arg.add_argument('--device',default='cuda')
    a = arg.parse_args()
    assert 0 <= a.warmup < a.steps
    cfg = json.loads(Path(a.config).read_text())
    torch.manual_seed(cfg['seed'])
    d = torch.device(a.device)
    data = Volumes(a.manifest)
    if len(data) == 0:
        raise ValueError('No training records')
    net = FieldNet(cfg['widths'],cfg['checkpointing']).to(d).train()
    opt = torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    sc = scaler_for(d,cfg)
    cuda = d.type == 'cuda'
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    reader = DataLoader(data, batch_size=1,shuffle=False,num_workers=0)
    stream = iter(reader)
    def report(row):
        print(json.dumps(row,allow_nan=False),file=log,flush=True)
    with a.log.open('x',encoding='utf-8') as log:
        report(dict(device=torch.cuda.get_device_name() if cuda else 'cpu',torch=torch.__version__,
                    params=sum(p.numel() for p in net.parameters()),cfg=cfg,n_records=len(data)))
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(a.steps):
            sync()
            t = time.perf_counter()
            b = next(stream,None)
            if b is None:
                stream = iter(reader)
                b = next(stream)
            read = time.perf_counter()-t
            loss, metrics = forward(net,b,d,cfg)
            sc.scale(loss).backward()
            norm = step(net,opt,sc,cfg)
            sync()
            elapsed = time.perf_counter()-t
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite gradient, no estimate reported")
            if i >= a.warmup:
                times.append(elapsed)
            report(dict(index=i,warmup=i<a.warmup,shape=list(b['labels'].shape),read_s=read,
                        total_s=elapsed,gradient_norm=float(norm),
                        metrics={k:float(v) for k,v in metrics.items()},
                        peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0))
        report(dict(done=True,steady_n=len(times),mean_s=statistics.mean(times),
                    median_s=statistics.median(times),min_s=min(times),max_s=max(times)))


if __name__ == '__main__':
    main()
