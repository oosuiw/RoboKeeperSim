"""Offline A/B replay of point identification, onset and continuous commands."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import torch

from rk_sim.result_paths import new_run
from rl.roi_semantic import SemanticStream
from rl.zone_control import ZoneStream
from tools.train_roi_semantic import scores


@torch.no_grad()
def evaluate(paths, old, new, forbidden):
    confusion = torch.zeros(3,3,dtype=torch.long)
    binary = torch.zeros(2,2,dtype=torch.long)
    selected = torch.zeros_like(binary)
    items = []
    for path in paths:
        meta = json.loads(path.with_suffix('.json').read_text())
        if meta['seed'] in forbidden:
            raise ValueError(f'Shared seed in {path}')
        rows = torch.load(path, weights_only=True, map_location='cpu')
        old.reset()
        new.reset()
        actions = [[], []]
        last = None
        for r in rows:
            p = r['points']
            dt = .05 if last is None else .001*(r['ms']-last)
            last = r['ms']
            for a, stream in zip(actions, (old,new)):
                a.append(stream.step(p,dt))
            if 'entity' not in r:
                continue
            valid = p[:,5]!=0
            ids = r['entity'][valid]
            expected = torch.where(ids==6, 0, torch.where(ids==8,1,2))
            prob = new.probabilities[valid]
            pred = torch.where(prob[:,0]>=.5,0,1+prob[:,1:].argmax(1))
            confusion += (3*expected+pred).bincount(minlength=9).reshape(3,3)
            for cm, choose in [(binary,old.net.ball(old.net.encoder(p)).flatten()>=0),
                               (selected,old.net.direction.select(p))]:
                cm += ((ids!=6).long()*2+(~choose[valid]).long()).bincount(minlength=4).reshape(2,2)
        first = next((i for i,r in enumerate(rows) if r['moving_count']),len(rows))
        item = dict(file=str(path), case=meta['case'], first=first, scans=len(rows), moving=first<len(rows))
        for k, a in zip(('old','new'),actions):
            start = next((i for i,x in enumerate(a) if x),len(a))
            item[k] = dict(early=start<first, on_time=start==first and first<len(a),
                           late=start>first, correct=start==first and first<len(a) and a[first]==meta['zone'],
                           missing_after=sum(int(x==0) for x in a[start:]),
                           switches=sum(x!=y for x,y in zip(a[start:],a[start+1:])),
                           zone_hits=sum(x==meta.get('zone') for x in a[first:]), start=start)
        items.append(item)
    metrics = dict(points=scores(confusion), binary=scores(binary), direction=scores(selected))
    groups = defaultdict(list)
    for r in items:
        groups['all'].append(r)
        groups[r['case']].append(r)
    for name, rows in groups.items():
        metrics[name] = dict(n=len(rows), moving=sum(r['moving'] for r in rows),
                             flight_scans=sum(r['scans']-r['first'] for r in rows))
        for k in ('old','new'):
            metrics[name][k] = {key:sum(r[k][key] for r in rows) for key in rows[0][k] if key!='start'}
    return items, metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('gate','controller','points','onset'):
        p.add_argument(name, type=Path)
    p.add_argument('folders', type=Path, nargs='+')
    p.add_argument('--independent-selector', action='store_true',
                   help='Keep the existing independent selector for direction')
    args = p.parse_args()
    torch.set_num_threads(1)
    src = json.loads((args.points.parent/'manifest.json').read_text())
    forbidden = set(src['train_seeds']+src['dev_seeds'])
    old = ZoneStream(args.gate,args.controller)
    new = SemanticStream(args.gate,args.controller,args.points,args.onset,
                         independent_selector=args.independent_selector)
    out = new_run('experiments/학습','semantic_replay')
    print(out,flush=True)
    (out/'inputs.json').write_text(json.dumps(vars(args),default=str,indent=2))
    for i,folder in enumerate(args.folders):
        paths = sorted(folder.glob('*.pt'))
        if not paths:
            raise ValueError(folder)
        rows, metrics = evaluate(paths,old,new,forbidden)
        print(folder,metrics['all'],flush=True)
        (out/f'{i}.json').write_text(json.dumps(dict(folder=str(folder),metrics=metrics,rows=rows),indent=2))


if __name__=='__main__':
    main()
