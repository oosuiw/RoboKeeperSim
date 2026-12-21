"""Calibrate the frame decision after a missing sweep using only development scans."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from rl.ball_presence import BallObserver,scan_features
from tools.train_ball_presence import read


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('dev',type=Path,nargs='+')
    args=ap.parse_args()
    torch.set_num_threads(1)
    m=BallObserver(args.model)
    meta=json.loads((args.model.parent/'start.json').read_text())
    data,info=read(args.dev)
    if not {r['seed'] for r in info}.issubset(meta['dev_seeds']):
        raise ValueError('Need development data')
    counts=[]
    for j in range(0,len(data),32):
        part=data[j:j+32]
        x=torch.cat([s[0] for s in part])
        labels=torch.cat([s[1] for s in part])
        ns=[len(s[2]) for s in part]
        ix=torch.arange(sum(ns)).repeat_interleave(torch.tensor([n for s in part for n in s[2]]))
        q=m.classify(x,ix,sum(ns))
        feat=scan_features(x,q,ix,sum(ns))
        pred=m.motion(pad_sequence(feat.split(ns),batch_first=True))[0]
        frame=torch.cat([a[:n,0] for a,n in zip(pred,ns)])
        def peak(v):
            return torch.zeros(sum(ns)).scatter_reduce_(0,ix,v.float(),reduce='amax')
        cold=peak(x[:,17])==0
        good=peak((labels==0)*q[:,0])
        has=peak(labels==0)>0
        counts.append(torch.stack((feat[:,19],frame,good,has.float()),1)[cold])
    high,score,correct,truth=torch.cat(counts).T
    truth=truth.bool()
    trials=[]
    for cut in (0.,-1.,-2.,-3.,-4.,-5.,-6.):
        accept=(score>=cut)&(high>=m.thresholds[0])
        miss=int((truth&(~accept|(correct<m.thresholds[0]))).sum())
        false=int((~truth&accept).sum())
        trials.append(dict(cut=cut,miss=miss,false=false))
    best=min((d for d in trials if d['false']<=trials[0]['false']),key=lambda d:(d['miss'],-d['cut']))
    meta['cold_calibration']=dict(trials=trials,selected=best,positives=int(truth.sum()),
                                  negatives=int((~truth).sum()),sources=list(map(str,args.dev)))
    ck=torch.load(args.model,map_location='cpu',weights_only=True)
    ck['cold_cut']=best['cut']
    args.out.mkdir(exist_ok=False)
    (args.out/'start.json').write_text(json.dumps(meta,indent=2))
    torch.save(ck,args.out/'observer.pt')
    print(meta['cold_calibration'])


if __name__=='__main__':
    main()
