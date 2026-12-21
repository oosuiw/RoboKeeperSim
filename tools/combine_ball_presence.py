"""Combine two trained membership heads that share a semantic encoder."""
import argparse
import json
from pathlib import Path

import torch

from rl.zone_control import file_digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('primary',type=Path)
    parser.add_argument('companion',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--adaptive',action='store_true')
    args=parser.parse_args()
    model,secondary=[torch.load(p,map_location='cpu',weights_only=True)
                     for p in (args.primary,args.companion)]
    if any(not torch.equal(v,secondary['front'][key]) for key,v in model['front'].items()):
        raise ValueError('Incompatible encoders')
    a,b=[json.loads((p.parent/'start.json').read_text()) for p in (args.primary,args.companion)]
    for key in ('train_seeds','dev_seeds'):
        a[key]=sorted(set(a[key])|set(b[key]))
    if set(a['train_seeds'])&set(a['dev_seeds']):
        raise ValueError('Development data used to train a component')
    model['companion']=secondary['membership']
    model['adaptive']=args.adaptive
    meta=dict(adaptive=args.adaptive,train_seeds=a['train_seeds'],dev_seeds=a['dev_seeds'],thresholds=model['thresholds'],
              components={str(p):file_digest(p) for p in (args.primary,args.companion)})
    args.out.mkdir(exist_ok=False)
    (args.out/'start.json').write_text(json.dumps(meta,indent=2))
    torch.save(model,args.out/'observer.pt')


if __name__=='__main__':
    main()
