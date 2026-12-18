"""Deterministic grouped internal holdout. No access to independent test data."""
import argparse
import hashlib
import json
from pathlib import Path


def partition(rows, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError('Invalid fraction')
    groups = {}
    parent = {}
    def root(x):
        parent.setdefault(x,x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def merge(a,b):
        a,b = sorted((root(a),root(b)))
        parent[b] = a
    for r in rows:
        if r['split'] != 'train':
            raise ValueError('Only use a new unsplit development manifest')
        subject = r['subject']
        root(subject)
        for k in ('head','family','person'):
            value = r.get(k)
            if value not in ('',None,'unknown'):
                merge(subject,groups.setdefault((k,value),subject))
    cluster = {s:root(s) for s in parent}
    order = sorted(set(cluster.values()),
                   key=lambda s:hashlib.sha256(f'{seed}/{s}'.encode()).hexdigest())
    if len(order)<2:
        raise ValueError('At least two independent groups required')
    dev = set(order[:max(1,min(len(order)-1,round(len(order)*fraction)))])
    return [dict(r,split='dev' if cluster[r['subject']] in dev else 'train') for r in rows]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--fraction',type=float,default=.2)
    p.add_argument('--seed',type=int,default=20261218)
    a=p.parse_args()
    if a.manifest.resolve().parent!=a.output.resolve().parent:
        raise ValueError('Keep the new manifest beside the original to preserve relative paths')
    rows=[json.loads(x) for x in a.manifest.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    tagged=partition(rows,a.fraction,a.seed)
    with a.output.open('x',encoding='utf8') as f:
        for r in tagged:
            print(json.dumps(r,ensure_ascii=False),file=f)
    for split in ('train','dev'):
        selected=[r for r in tagged if r['split']==split]
        print(split,len(set(r['subject'] for r in selected)),len(selected))
    print('sha256',hashlib.sha256(a.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
