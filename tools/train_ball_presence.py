"""Supervised point membership, independent of any arrival or response policy."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from rl.ball_presence import Membership, encoded
from rl.roi_semantic import load_points
from rl.zone_control import load_perception,file_digest
from tools.train_roi_semantic import scores


def read(paths):
    seqs, metadata = [], []
    for p in paths:
        state=torch.load(p,weights_only=True,map_location='cpu')
        seqs.extend(state['sequences'])
        metadata.extend(state['metadata'])
    return seqs,metadata


@torch.no_grad()
def pack(data,front):
    feat=torch.cat([s[0] for s in data])
    y=torch.cat([s[1] for s in data])
    if (y[feat[:,5]!=0]<0).any():
        raise ValueError('Unlabelled training return')
    x=torch.cat([encoded(front,p) for p in feat.split(16384)])
    return x,y


def model_inputs(dirpath):
    gate=load_perception(dirpath/'gate.pt')
    return load_points(gate,dirpath/'gate.pt',dirpath/'points.pt')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('base',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--train',nargs='+',type=Path,required=True)
    ap.add_argument('--dev',nargs='+',type=Path,required=True)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--epochs',type=int,default=14)
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(9208)
    train,tr=read(args.train)
    dev,dv=read(args.dev)
    a={r['seed'] for r in tr}
    b={r['seed'] for r in dv}
    if a & b:
        raise ValueError('Shared training and calibration seeds')
    if (args.out/'membership.pt').exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True,exist_ok=True)
    meta=dict(train=len(train),dev=len(dev),train_seeds=sorted(a),dev_seeds=sorted(b),config=vars(args))
    net=Membership()
    if args.resume:
        ck=torch.load(args.resume,map_location='cpu',weights_only=True)
        if ck['front_hash']!=file_digest(args.base/'points.pt'):
            raise ValueError('Different front end')
        net.load_state_dict(ck['model'])
    front=model_inputs(args.base)
    tx,ty=pack(train,front)
    vx,vy=pack(dev,front)
    idx=(ty>=0).nonzero().flatten()
    counts=ty[idx].bincount(minlength=3)
    meta['counts']=counts.tolist()
    print('points',meta['counts'],flush=True)
    (args.out/'manifest.json').write_text(json.dumps(meta,default=str,indent=2))
    weights=(counts.max()/counts).sqrt().clamp(max=3)
    weights[0]*=1.35
    opt=torch.optim.AdamW(net.parameters(),lr=.0013 if args.resume else .004)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00055)
    best=-1
    reports=[]
    for epoch in range(args.epochs):
        net.train()
        for batch in idx[torch.randperm(len(idx))].split(8192):
            x=tx[batch]
            r=torch.rand(len(x))
            # Missing context must not force a negative decision.
            x[r<.20,13:23]=0
            x[r<.10,33:]=0
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(x),ty[batch],weight=weights)
            loss.backward()
            opt.step()
        sch.step()
        with torch.no_grad():
            net.eval()
            q=torch.cat([net(d).softmax(1) for d in vx.split(16384)])
            pred=torch.where(q[:,0]>=.5,0,1+q[:,1:].argmax(1))
            ii=(vy>=0)
            m=scores((vy[ii]*3+pred[ii]).bincount(minlength=9).reshape(3,3))
            reports.append(m)
            val=m['f1'][0]+.15*m['recall'][0]+.05*m['f1'][1]
            if val>best:
                best=val
                winner=copy.deepcopy(net.state_dict())
                chosen=epoch+1
        print(epoch+1,m['precision'][0],m['recall'][0],m['f1'][0],flush=True)
    torch.save(dict(model=winner,epoch=chosen,front_hash=file_digest(args.base/'points.pt')),args.out/'membership.pt')
    (args.out/'scores.json').write_text(json.dumps(dict(epoch=chosen,history=reports),indent=2))


if __name__=='__main__':
    main()
