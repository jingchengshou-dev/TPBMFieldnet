"""Single-process or torchrun DDP training. One native grid per GPU."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import time
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset
from .data import Volumes
from .model import FieldNet
from .engine import forward, scaler_for, step


def save(path, payload):
    tmp = path.with_suffix('.pending')
    with tmp.open('wb') as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def lr_for(i, count, cfg):
    warmup = max(1, math.ceil(count*cfg['warmup_fraction']))
    if i < warmup:
        return cfg['lr']*(i+1)/warmup
    phase = (i-warmup+1)/max(1,count-warmup)
    blend = 0.5*(1+math.cos(math.pi*phase))
    return cfg['lr']*(cfg['min_lr_ratio']+(1-cfg['min_lr_ratio'])*blend)


@torch.no_grad()
def evaluate(net, dataset, device, cfg):
    # No padded duplicates. Each development subject contributes equal weight.
    net.eval()
    stats = {}
    for r, b in zip(dataset.items, DataLoader(dataset, batch_size=1)):
        _, vals = forward(net,b,device,cfg)
        stats.setdefault(r['subject'], []).append({k:float(v) for k,v in vals.items()})
    if not stats:
        return {}
    return {k:sum(sum(s[k] for s in v)/len(v) for v in stats.values())/len(stats)
            for k in ('loss','log_mae','roi_abs_rel','absorbed_abs_W')}


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('manifest',type=Path)
    arg.add_argument('out',type=Path)
    arg.add_argument('--config',type=Path,default=Path('configs/base.json'))
    arg.add_argument('--resume',action='store_true')
    arg.add_argument('--device',choices=('cuda','cpu'),default='cuda' if torch.cuda.is_available() else 'cpu')
    a = arg.parse_args()
    cfg = json.loads(a.config.read_text(encoding='utf8'))
    world = int(os.environ.get('WORLD_SIZE',1))
    local = int(os.environ.get('LOCAL_RANK',0))
    rank = int(os.environ.get('RANK',0))
    cuda = a.device == 'cuda'
    if cuda:
        torch.cuda.set_device(local)
    d = torch.device('cuda',local) if cuda else torch.device('cpu')
    if world > 1:
        dist.init_process_group('nccl' if cuda else 'gloo')
    torch.manual_seed(cfg['seed'])
    data, dev = [Volumes(a.manifest,split) for split in ('train','dev')]
    if not data or cfg['epochs'] <= 0 or cfg['accumulate'] <= 0 or len(cfg['weights']) != 4:
        raise ValueError('Empty training data or invalid config')
    if rank == 0:
        if a.resume:
            if not (a.out/'last.pt').is_file():
                raise FileNotFoundError('Cannot resume without last.pt')
        else:
            a.out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    sig = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    net = FieldNet(cfg['widths'],cfg['checkpointing']).to(d)
    opt = torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    sc = scaler_for(d,cfg)
    sampler = DistributedSampler(data,world,rank,shuffle=True,seed=cfg['seed'])
    accum = cfg['accumulate']
    steps = math.ceil(len(sampler)/accum) * cfg['epochs']
    epoch0 = offset = updates = 0
    best = math.inf
    if a.resume:
        ck = torch.load(a.out/'last.pt',map_location='cpu',weights_only=True)
        if (ck['config'],ck['manifest'],ck['world']) != (cfg,sig,world):
            raise ValueError('Resume requires matching manifest, configuration and world size')
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sc.load_state_dict(ck['scaler'])
        epoch0, offset, updates, best = [ck[k] for k in ('epoch','offset','updates','best')]
    model = DistributedDataParallel(net,device_ids=[local] if cuda else None) if world>1 else net

    def checkpoint(epoch, cursor, improved=False):
        if rank != 0:
            return
        state = dict(config=cfg,model=net.state_dict(),epoch=epoch,offset=cursor,updates=updates,
                     best=best,manifest=sig,world=world)
        if improved:
            save(a.out/'best.pt',state)
        save(a.out/'last.pt',dict(state,optimizer=opt.state_dict(),scaler=sc.state_dict()))

    for epoch in range(epoch0,cfg['epochs']):
        model.train()
        sampler.set_epoch(epoch)
        order = list(sampler)
        start = offset if epoch==epoch0 else 0
        reader = DataLoader(Subset(data,order[start:]),batch_size=1,num_workers=0)
        begin = time.monotonic()
        total = torch.zeros(2,device=d,dtype=torch.float64)
        for i,b in enumerate(reader,start=start):
            n = min(accum,len(order)-(i//accum)*accum)
            apply = (i+1)%accum==0 or i+1==len(order)
            ctx = nullcontext() if world==1 or apply else model.no_sync()
            with ctx:
                loss, _ = forward(model,b,d,cfg)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                sc.scale(loss/n).backward()
            total[0] += loss.detach()
            total[1] += 1
            if apply:
                for g in opt.param_groups:
                    g['lr'] = lr_for(updates,steps,cfg)
                norm = step(model,opt,sc,cfg)
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite gradient. Inspect prior checkpoint')
                updates += 1
                if updates % cfg['save_every_updates'] == 0 and i+1<len(order):
                    checkpoint(epoch,i+1)
        if world > 1:
            dist.all_reduce(total)
        # Split development inference across ranks, grouping statistics by subject.
        if world > 1:
            parts = [None]*world
            dev_subjects = sorted({r['subject'] for r in dev.items})
            assigned = set(dev_subjects[rank::world])
            local_dev = Volumes(a.manifest,'dev')
            local_dev.items = [r for r in local_dev.items if r['subject'] in assigned]
            local_scores = evaluate(net,local_dev,d,cfg)
            dist.all_gather_object(parts,(len(assigned),local_scores))
            scores = ({k:sum(n*s[k] for n,s in parts if n)/len(dev_subjects)
                       for k in parts[0][1]} if dev_subjects else {})
        else:
            scores = evaluate(net,dev,d,cfg)
        improved = bool(scores) and scores['loss'] < best
        if improved:
            best = scores['loss']
        checkpoint(epoch+1,0,improved)
        if rank==0:
            report = dict(epoch=epoch+1,updates=updates,train_mean=float(total[0]/total[1]),
                          resumed_at=start,dev=scores,duration_s=time.monotonic()-begin)
            with (a.out/'metrics.jsonl').open('a',encoding='utf8') as f:
                print(json.dumps(report,allow_nan=False),file=f)
            print(report,flush=True)
        if world>1:
            dist.barrier()
    if world>1:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
