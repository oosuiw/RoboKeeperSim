"""Replay the isolated observer. Real candidate coverage is not point-level recall."""
import argparse
import json
from collections import Counter,defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from rk_sim.result_paths import new_run
from rl.ball_presence import BallObserver,scan_features
from tools.train_roi_semantic import scores


def onset_stats(rows):
    counts=Counter()
    for row in rows:
        first,start,n=row['first'],row['start'],row['n']
        counts['sequences']+=1
        if first==n:
            counts['quiet']+=1
            counts['false_start']+=int(start<n)
        else:
            counts['shots']+=1
            key='miss' if start==n else 'early' if start<first else 'exact' if start==first else 'late'
            counts[key]+=1
            counts['one_late']+=int(start==first+1 and start<n)
    return dict(counts)


@torch.inference_mode()
def simulation(model,path,excluded):
    raw=torch.load(path,map_location='cpu',weights_only=True)
    if any(m['seed'] in excluded for m in raw['metadata']):
        raise ValueError('Train or validation leakage')
    seqs=raw['sequences']
    cm=torch.zeros(2,2,dtype=torch.long)
    counts=Counter()
    rows=[]
    pc,vc,sc=model.thresholds
    for j in range(0,len(seqs),32):
        part=seqs[j:j+32]
        x=torch.cat([s[0] for s in part])
        labels=torch.cat([s[1] for s in part])
        ns=[len(s[2]) for s in part]
        ix=torch.arange(sum(ns)).repeat_interleave(torch.tensor([l for s in part for l in s[2]]))
        if model.adaptive:
            q=model.classify(x,ix,sum(ns))
        else:
            q=torch.cat([model.classify(d) for d in x.split(16384)])
        f=scan_features(x,q,ix,sum(ns))
        v=torch.nn.utils.rnn.pad_sequence(f.split(ns),batch_first=True)
        logits=model.motion(v)[0]
        logits=torch.cat([a[:k] for a,k in zip(logits,ns)])
        history=torch.zeros(sum(ns)).scatter_reduce_(0,ix,x[:,17],reduce='amax')
        visible=(f[:,19]>=pc)&(logits[:,0]>=torch.where(history>0,vc,model.cold_cut))
        begin=visible&(logits[:,1]>=sc)
        use=visible[ix]&(q[:,0]>=pc)&(x[:,5]!=0)
        valid=labels>=0
        cm+=((labels[valid]!=0).long()*2+(~use[valid]).long()).bincount(minlength=4).reshape(2,2)
        def frame_any(t):
            return torch.zeros(sum(ns)).scatter_reduce_(0,ix,t.float(),reduce='amax')>0
        has=frame_any(labels==0)
        hit=frame_any(use&(labels==0))
        labelled=frame_any(valid)
        if raw.get('absent'):
            labelled[:]=True
        counts['frames']+=len(has)
        counts['with_ball']+=int(has.sum())
        counts['ball_hit']+=int(hit.sum())
        counts['without_ball']+=int((labelled&~has).sum())
        counts['false_seen']+=int((labelled&~has&visible).sum())
        for k,(b,h,a) in enumerate(zip(begin.split(ns),hit.split(ns),has.split(ns))):
            if model.adaptive:
                vis=visible.split(ns)[k]
                b=b & torch.nn.functional.pad(vis.float(),(4,0)).unfold(0,4,1)[:-1].any(1)
            first=part[k][3]
            meta=raw['metadata'][j+k]
            start=int(b.nonzero()[0,0]) if b.any() else len(b)
            if first<len(b) and a[first]:
                counts['first_observable']+=1
                counts['first_hit']+=int(h[first])
            rows.append(dict(case=meta['case'],file=meta['path'],first=first,start=start,n=len(b)))
    by_case={c:onset_stats([r for r in rows if r['case']==c]) for c in sorted({r['case'] for r in rows})}
    return dict(frames=dict(counts),points=scores(cm) if cm.sum() else None,onset=onset_stats(rows),
                by_case=by_case,rows=rows)


@torch.inference_mode()
def real(model,path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    counts=defaultdict(Counter)
    timings=[]
    shots=[]
    scans=[]
    for source,rows in data:
        model.reset()
        last=None
        first=next(i for i,r in enumerate(rows) if r[-1])
        name=rows[first][-1]
        starts=[]
        for i,(ts,sid,p,phase) in enumerate(rows):
            dt=.05 if last is None else (ts-last)*1e-9
            last=ts
            tick=time.perf_counter_ns()
            result=model.step(p,dt)
            timings.append((time.perf_counter_ns()-tick)*1.e-6)
            if result.shot_started:
                starts.append(i)
            if not phase:
                continue
            region=p[:,5]!=0
            if phase=='stationary':
                region &= (p[:,0]*9>8.1)&(p[:,0]*9<8.8)&(p[:,1].abs()<.30)&(p[:,2]<.6)
            n=int(region.sum())
            kept=int((region&result.ball_mask).sum())
            other=int((~region&result.ball_mask).sum())
            for key in [phase,phase+'/s'+str(sid)]:
                counts[key].update(scans=1,nonempty=int(n>0),any=int(kept>0),three=int(kept>=3),
                                   points=n,kept=kept,outside=other,others=int((~region&(p[:,5]!=0)).sum()),
                                   outside_frames=int(other>0))
            scans.append(dict(source=source,phase=phase,ts=ts,sensor=sid,n=n,kept=kept,outside=other,
                              max_score=float(result.ball_probability.max()),shot_started=result.shot_started))
        if name in ('stationary','dec19_first','bag_first'):
            shots.append(dict(source=source,case=name,first=len(rows) if name=='stationary' else first,
                              n=len(rows),start=starts[0] if starts else len(rows)))
        assert len(starts)<=1
    by_case={c:onset_stats([r for r in shots if r['case']==c]) for c in sorted({r['case'] for r in shots})}
    return dict(summary=dict(counts),onset=by_case,shots=shots,scans=scans,
                ms=dict(n=len(timings),p50=np.median(timings),p95=np.quantile(timings,.95),
                        over50=sum(t>50 for t in timings)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('observer',type=Path)
    p.add_argument('--real',type=Path)
    p.add_argument('--sim',type=Path,nargs='+')
    args=p.parse_args()
    torch.set_num_threads(1)
    model=BallObserver(args.observer)
    out=new_run('sim2real','ball_observer_eval')
    print(out,flush=True)
    (out/'inputs.json').write_text(json.dumps(vars(args),default=str,indent=2))
    if args.real:
        result=real(model,args.real)
        (out/'real.json').write_text(json.dumps(result,indent=2))
        print('real',result['onset'],flush=True)
        for k,v in result['summary'].items():
            if '/' not in k:
                print(k,v['any'],v['scans'],v['outside'],flush=True)
    if args.sim:
        meta=json.loads((args.observer.parent/'start.json').read_text())
        excluded=set(meta['train_seeds']+meta['dev_seeds'])
        for path in args.sim:
            result=simulation(model,path,excluded)
            (out/(path.stem+'.json')).write_text(json.dumps(result,indent=2))
            print(path.stem,result['onset'],result['frames'],flush=True)


if __name__=='__main__':
    main()
