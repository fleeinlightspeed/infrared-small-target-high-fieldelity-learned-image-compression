"""Test only after the validation lock. Results never enter training or selection."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from shared28 import CAP,fix_precision,read,write,bind,digest,stamp
from protocol28 import round_dir,policy_path,ARMS
import score_packets

def test_locked(root,models,lock,steps=(CAP,)):
    assert lock.exists()
    spec={k:digest(f) for k,f in models.items()}
    bind(root/'evaluation_lock.json',dict(decision=digest(lock),weights=spec,steps=list(steps)))
    args=SimpleNamespace(out=root/'test',group='test',limit=0,steps=list(steps),
                         masks=Path('overnight-1227/masks'),
                         weights=[k+'='+str(f) for k,f in models.items()])
    stamp('TESTING',root.name,spec)
    score_packets.run(args)
    config=read(args.out/'config.json')
    assert config['weights']==spec
    summary=read(args.out/'summary.json')
    assert all(v['images']==664 and v['bytes']<=summary['L']['bytes'] for v in summary.values())
    assert len(read(args.out/'rows.json'))==664*(len(models)*len(steps)+1)
    bind(root/'test.done.json',dict(config=digest(args.out/'config.json'),
         packet_rows=digest(args.out/'rows.json'),metrics=digest(args.out/'summary.json'),
         decision=digest(lock)))
    stamp('TESTED',root.name)


def run(arm,i):
    fix_precision()
    root=round_dir(arm,i)
    lock=root/'selection.json'
    cfg=read(lock)
    weights={}
    for k in ('best','last','stable'):
        f=policy_path(root,cfg[k])
        assert digest(f)==cfg[k+'_sha']
        weights[k.title()]=f
    test_locked(root,weights,lock)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=list(ARMS))
    p.add_argument('round',type=int)
    a=p.parse_args()
    run(a.arm,a.round)
