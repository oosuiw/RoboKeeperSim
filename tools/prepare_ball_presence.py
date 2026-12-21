"""Build causal perception examples, including synthetic clutter and missing returns."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from rl.ball_presence import spatial
from tools.train_roi_semantic import files


def augment(p, ids, offset, rng, isolate, speckle):
    good = (p[:,5]!=0)
    if isolate:
        good &= ids==6
    if rng.random()<.25:
        good &= torch.from_numpy(rng.random(len(good))>.23)
    x, ids = p[good].clone(), ids[good]
    if len(x):
        x[:,0] += offset[0]/9
        x[:,1] += offset[1]
        x[:,2] += offset[2]
        x[:,4] += offset[2]/(x[:,0].clamp_min(.15)*.15)/95
        x[:,3] += offset[3]
        x[:,0] += torch.from_numpy(rng.normal(0,.0012,len(x)))
    if speckle and rng.random()<.35:
        u = torch.zeros((rng.integers(1,5),13))
        u[:,0] = torch.from_numpy(rng.uniform(.15,.85,len(u)))/9
        u[:,1] = torch.from_numpy(rng.uniform(-.16,.16,len(u)))
        u[:,2] = torch.from_numpy(rng.uniform(.2,.55,len(u)))
        u[:,3] = torch.from_numpy(rng.uniform(-1.,-.3,len(u)))
        u[:,4] = torch.from_numpy(rng.uniform(.1,.75,len(u)))
        u[:,5] = p[0,5] if p[0,5] else 1
        x = torch.cat([x,u])
        ids = torch.cat([ids,ids.new_full((len(u),),7)])
    if not len(x):
        return p.new_zeros((1,13)), ids.new_zeros((1,))
    xyz = x[:,:3].numpy().astype(float)*[9.,1.,1.]
    d, k = cKDTree(xyz).query(xyz,k=5,distance_upper_bound=.32)
    v = xyz[np.minimum(k,len(x)-1)]-xyz[:,None]
    v[~np.isfinite(d)] = 0
    x[:,6:9] = torch.from_numpy(np.ptp(v,axis=1)*5)
    x[:,9:11] = torch.from_numpy(np.minimum(d[:,[1,4]],.32)*5)
    x[:,11] = ((8.4-9*x[:,0])*3).clamp(-3,3)
    x[:,12] = x[:,1].abs()
    return x, ids


def sequence(rows, rng=None, clean=False, absent=False, gaps=False):
    history, last = (), None
    features, labels, lengths, motion = [], [], [], []
    if rng is not None:
        offset = rng.uniform([-.28,-.50,-.015,-.04],[.15,.50,.165,.04])
    if gaps:
        # Random sensor loss. Keep real scan intervals, including single-sensor replay.
        rows=rows[int(rng.integers(2))::2]
    for i,r in enumerate(rows):
        p = r['points']
        ids = r.get('entity',torch.full((len(p),),-1,dtype=torch.long))
        if absent:
            # Negative examples. No hidden neighbour features from removed returns.
            if rng is None:
                raise ValueError('Empty-scene augmentation needs a seed')
            ids = ids.clone()
            p = p.clone()
            p[ids==6,5] = 0
        if rng is not None:
            p, ids = augment(p,ids,offset,rng,clean,not gaps)
        dt = .05 if last is None else (r['ms']-last)*.001
        last = r['ms']
        x, history = spatial(p,history,dt)
        features.append(x)
        labels.append(torch.where(ids==6,0,torch.where(ids==8,1,torch.where(ids>0,2,-1))).long())
        lengths.append(len(x))
        motion.append(bool(r['moving_count']) and (rng is None or bool((ids==6).any())))
    return torch.cat(features),torch.cat(labels),lengths,next((i for i,b in enumerate(motion) if b),len(rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('folders',nargs='+',type=Path)
    p.add_argument('--augment',action='store_true')
    p.add_argument('--absent',action='store_true')
    p.add_argument('--gaps',action='store_true')
    p.add_argument('--limit',type=int)
    p.add_argument('--exclude',type=Path,help='Skip previously examined sequences')
    p.add_argument('--seed',type=int,default=43441)
    args=p.parse_args()
    if (args.gaps or args.absent) and not args.augment:
        p.error('--gaps and --absent require --augment')
    if args.output.exists():
        raise FileExistsError(args.output)
    paths=files(args.folders)
    if args.exclude:
        other=torch.load(args.exclude,weights_only=True,map_location='cpu')
        used={r['path'] for r in other['metadata']}
        paths=[p for p in paths if str(p) not in used]
        if not paths:
            raise ValueError('No remaining sequences')
    rng=np.random.default_rng(args.seed)
    if args.limit and len(paths)>args.limit:
        paths=list(rng.choice(paths,args.limit,replace=False))
    seqs=[]; meta=[]
    for j,path in enumerate(paths):
        info=json.loads(path.with_suffix('.json').read_text())
        rows=torch.load(path,weights_only=True,map_location='cpu')
        if args.augment and 'entity' not in rows[0]:
            raise ValueError('Cannot train without per-point labels')
        seqs.append(sequence(rows,rng if args.augment else None,clean=((j%3==0 or args.gaps) and not args.absent),absent=args.absent,gaps=args.gaps))
        meta.append(dict(path=str(path),seed=info['seed'],case=info['case']))
        if (j+1)%200==0:
            print('prepared',j+1,flush=True)
    torch.save(dict(sequences=seqs,metadata=meta,augmented=args.augment,absent=args.absent,gaps=args.gaps),args.output)
    print('complete',len(seqs),flush=True)


if __name__=='__main__':
    main()
