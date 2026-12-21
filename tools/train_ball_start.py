"""Train frame presence and first measured motion. No direction labels."""
import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from rl.ball_presence import Membership,StartNet,encoded,scan_features
from rl.zone_control import file_digest
from tools.train_ball_presence import model_inputs,read


@torch.no_grad()
def summarize_sequences(data,front,net):
    features,peaks,truth=[],[],[]
    for j in range(0,len(data),48):
        part=data[j:j+48]
        x=torch.cat([s[0] for s in part])
        y=torch.cat([s[1] for s in part])
        lengths=[len(s[2]) for s in part]
        idx=torch.arange(sum(lengths)).repeat_interleave(torch.tensor([n for s in part for n in s[2]]))
        q=torch.cat([net(encoded(front,d)).softmax(1) for d in x.split(16384)])
        agg=scan_features(x,q,idx,sum(lengths))
        features.extend(agg.split(lengths))
        peaks.extend(agg[:,19].split(lengths))
        ball=torch.zeros(sum(lengths)).scatter_reduce_(0,idx,(y==0).float(),reduce='amax')
        truth.extend(ball.split(lengths))
    mask=torch.arange(max(map(len,features)))[None]<torch.tensor(list(map(len,features)))[:,None]
    return (*(pad_sequence(a,batch_first=True) for a in (features,peaks,truth)),
            mask,torch.tensor([s[3] for s in data]))


def measure(logits,mask,peaks,truth,first,cuts):
    point,seen,start=cuts
    detect=(peaks>=point)&(logits[:,:,0]>=seen)&mask
    t=torch.arange(mask.size(1))[None].expand_as(mask)
    idx=t.masked_fill(~detect | (logits[:,:,1]<start),mask.size(1)).amin(1)
    motion=first<mask.sum(1)
    return dict(early=int((idx<first).sum()),exact=int(((idx==first)&motion).sum()),
                late=int(((idx>first)&motion).sum()),total=int(motion.sum()),
                no_shot=int((~motion).sum()),miss=int((~detect & (truth>0) & mask).sum()),
                false=int((detect & (truth==0)).sum()),seen=int((truth>0).sum()),
                negatives=int(((truth==0)&mask).sum()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path)
    p.add_argument('model',type=Path)
    p.add_argument('--train',nargs='+',type=Path,required=True)
    p.add_argument('--dev',nargs='+',type=Path,required=True)
    args=p.parse_args()
    torch.manual_seed(60722)
    torch.set_num_threads(2)
    front=model_inputs(args.base)
    ck=torch.load(args.model/'membership.pt',weights_only=True,map_location='cpu')
    if file_digest(args.base/'points.pt')!=ck['front_hash']:
        raise ValueError('Wrong semantic front')
    net=Membership().eval()
    net.load_state_dict(ck['model'])
    train,tr=read(args.train)
    dev,dv=read(args.dev)
    meta=json.loads((args.model/'manifest.json').read_text())
    ts={r['seed'] for r in tr}|set(meta['train_seeds'])
    ds={r['seed'] for r in dv}|set(meta['dev_seeds'])
    if ts&ds:
        raise ValueError('Shared seed')
    print('packing',len(train),len(dev),flush=True)
    x,peak,visible,mask,first=summarize_sequences(train,front,net)
    dx,dp,dy,dm,df=summarize_sequences(dev,front,net)
    model=StartNet()
    model.mean.copy_(x[mask].mean(0))
    model.scale.copy_(x[mask].std(0).clamp_min(.04))
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,32,eta_min=.0004)
    t=torch.arange(x.shape[1])[None,:]
    label=torch.stack([visible,(t>=first[:,None]).float()],2)
    w=torch.where(t==first[:,None],14.,torch.where(t<first[:,None],2.,1.))
    weights=torch.stack([torch.where(visible>0,1.,3.),w],2)
    print('train',x.shape,flush=True)
    best=-1e9
    for epoch in range(32):
        for batch in torch.randperm(len(x)).split(96):
            length=int(mask[batch].sum(1).max())
            z, _=model(x[batch,:length])
            loss=F.binary_cross_entropy_with_logits(z,label[batch,:length],reduction='none')
            opt.zero_grad(set_to_none=True)
            (loss*weights[batch,:length])[mask[batch,:length]].mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        sch.step()
        with torch.no_grad():
            logits=model(dx)[0]
            for start in (0.,1.,2.,3.,4.,5.,6.):
                cuts=(.5,0.,start)
                v=measure(logits,dm,dp,dy,df,cuts)
                merit=v['exact']-5*v['early']-.04*v['miss']-.12*v['false']
                if merit>best:
                    best=merit
                    chosen=epoch+1
                    state=copy.deepcopy(model.state_dict())
                    metrics=v
                    winner=cuts
            if epoch%5==0:
                print(epoch+1,chosen,winner,metrics,flush=True)
    output=args.model/'observer.pt'
    if output.exists():
        raise FileExistsError(output)
    torch.save(dict(format='ball-presence-v1',front=front.state_dict(),membership=net.state_dict(),
                    motion=state,thresholds=winner),output)
    report=dict(epoch=chosen,thresholds=winner,metrics=metrics,train=len(train),dev=len(dev),
                train_seeds=sorted(ts),dev_seeds=sorted(ds),config=vars(args))
    (args.model/'start.json').write_text(json.dumps(report,indent=2,default=str))
    print('done',winner,metrics)


if __name__=='__main__':
    main()
