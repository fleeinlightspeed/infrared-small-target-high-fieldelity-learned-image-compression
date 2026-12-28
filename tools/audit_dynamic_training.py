"""Verify data cuts and checkpoint selection independently of PyTorch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_overnight import ROOT, RESULTS, load, sha, write_table

DEFAULT = ['local/exact','align','seed2718','seed3141','linear','lin2718','lin3141',
           'patient','saver','pooled','matched','match2718','match3141','terminal','coded',
           *[f'{stage}{seed}' for seed in (1729,2718,3141) for stage in ('fixed','fixrl')]]


def audit(root,out,names):
    out.mkdir(exist_ok=True,parents=True)
    split = RESULTS/'seq32/split.json'
    groups = load(split)
    fit,hold = groups['train'][:583],groups['train'][583:]
    test = (ROOT/'experiments/code-editing/inputs/test.txt').read_text().splitlines()
    assert len(fit)==583 and len(hold)==64 and len(groups['val'])==16 and len(test)==664
    assert len(set(fit+hold+groups['val']+test))==1327
    work = root/'dynamic-1227'
    packs = {}
    for dirname,count in [('wide',1294),('terminaldata',647)]:
        d = work/dirname
        cfg = load(d/'config.json')
        sums = load(d/'hashes.json')
        assert len(sums)==count and cfg['fit']==fit and cfg['hold']==hold
        assert all(len(h)==64 for h in sums.values())
        packs[dirname] = sha((d/'hashes.json').read_bytes())
    models,history,metadata = [],[],{}
    for name in names:
        d = work/name
        cfg = load(d/'config.json')
        args = cfg['args']
        is_endpoint = 'group' in args and 'coded' in args
        assert cfg['fit']==fit and cfg['hold']==hold and cfg['split']==sha(split.read_bytes())
        if args.get('init'):
            assert sha((root/args['init']).read_bytes())==cfg['initial']
        if args.get('calibration'):
            folder = root/args['calibration']
            for f,h in cfg['calibration'].items():
                assert len(h)==64 and Path(f).name==f
                # Estimates are a large, reproducible intermediate. Check if present.
                if f!='estimates.pt' or (folder/f).exists():
                    assert sha((folder/f).read_bytes())==h
            assert load(folder/'config.json')['fit']==fit
            assert load(folder/'config.json')['hold']==hold
        if is_endpoint:
            assert cfg['files']=={'train':packs['wide'],'state':packs['terminaldata']}
            assert 0<=args['mix']<1
        else:
            assert cfg['teacher']==sha((root/'overnight-1227/actor_exact/grpo_best.pt').read_bytes())
            if args['observation']=='estimated':
                bank = load(work/'wide/hashes.json')
                assert cfg['files']=={n:bank['train/'+Path(n).stem+'.pt'] for n in fit+hold}
            assert cfg['parameters']==10983
        log = [json.loads(line) for line in (d/'metrics.jsonl').read_text().splitlines()]
        assert all(t['seconds']<=u['seconds'] for t,u in zip(log,log[1:]))
        for stage in (['grpo'] if is_endpoint else ['init','distill','grpo']):
            if (stage=='distill' and not args['warm']) or (stage=='grpo' and not args['epochs']):
                continue
            rows = [r for r in log if r['epoch']>0] if is_endpoint else [r for r in log if r['stage']==stage]
            want = [0] if stage=='init' else list(range(1,1+args['warm' if stage=='distill' else 'epochs']))
            assert [r['epoch'] for r in rows]==want
            def key(r):
                return r['hold']['gain'] if is_endpoint else r['score']
            winner = max(rows,key=key)
            p = d/(stage+'_best.pt')
            assert winner['sha']==sha(p.read_bytes()),p
            peak = [r['peak_mib'] for r in rows if r.get('peak_mib') is not None]
            models.append(dict(model=name,stage=stage,seed=args['seed'],epoch=winner['epoch'],
                 score=key(winner),criterion='render_and_encode' if is_endpoint else 'risk_adjusted_table',
                 train=583,hold=64,group=args['group'],device=args.get('device',cfg.get('device')),peak_mib=max(peak,default=None),
                 elapsed=rows[-1]['seconds'],sha256=winner['sha']))
            for r in rows:
                rec = dict(model=name,stage=stage,epoch=r['epoch'],best=r is winner,score=key(r),
                           seconds=r['seconds'],sha256=r['sha'])
                if is_endpoint:
                    rec.update({k:v for k,v in r['hold'].items() if k!='counts'})
                    rec.update(r['hold']['counts'])
                    rec.update(r['training'])
                else:
                    for n,v in r['hold'].items():
                        rec.update({k+n:x for k,x in v.items()})
                history.append(rec)
        metadata[name] = {k:v for k,v in cfg.items() if k not in ('fit','hold','files')}
        metadata[name].update(config=sha((d/'config.json').read_bytes()),
                              log=sha((d/'metrics.jsonl').read_bytes()))
    meta = dict(fit=fit,hold=hold,val=groups['val'],test_count=len(test),banks=packs,runs=metadata)
    (out/'runs.json').write_text(json.dumps(meta,allow_nan=False,indent=1))
    write_table(out/'models.csv',models)
    write_table(out/'history.csv',history)
    print('Verified',len(names),'runs,',len(models),'selected weights,',len(history),'training rows')


def rates(root,out):
    work = root/'dynamic-1227'
    cfg = load(work/'rate/config.json')
    rows = load(work/'rate/records.json')
    head = load(work/'head/summary.json')
    assert [r['name'] for r in rows]==cfg['fit']+cfg['hold']==load(RESULTS/'seq32/split.json')['train']
    assert head['files']['records.json']==sha((work/'rate/records.json').read_bytes())
    best = min(head['history'],key=lambda r:r['hold']['nll'])
    assert head['best']==best
    for k,file in head['args']['actor']:
        assert head['actors'][k]==sha((root/file).read_bytes())
    metrics = []
    prefixes = []
    for i,row in enumerate(rows):
        observed = set()
        for j,e in enumerate(row['prefix']):
            key = tuple(e['columns'])
            assert key==tuple(sorted(set(key))) and key not in observed and len(key)<=e['steps']<=32
            observed.add(key)
            prefixes.append(dict(name=row['name'],split='fit' if i<len(cfg['fit']) else 'hold',
                        position=j,count=len(key),pred_bits=e['pred_bits'],bytes=e['size'],base=row['size'],
                        over=e['size']>row['size'],endpoint=e['endpoint'],source=e['source'],sha=e['sha']))
    hold = [r for r in prefixes if r['split']=='hold']
    assert len(prefixes)==head['fit']+head['hold'] and len(hold)==head['hold']
    for name in ('linear','logistic','best'):
        for subset in ('hold','end'):
            group = [r for r in hold if subset=='hold' or r['endpoint']]
            values = head[name][subset]
            assert values['prefixes']==len(group)
            assert np.isclose(values['observed'],np.mean([r['over'] for r in group]))
            metrics.append(dict(variant=name,scope=subset,**values))
    write_table(out/'prefixes.csv',prefixes)
    write_table(out/'calibration.csv',metrics)
    (out/'head.json').write_text(json.dumps(head,indent=1))
    print('Checked',len(prefixes),'coded prefixes,',sum(r['over'] for r in prefixes),'overflows')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--runs',nargs='+',default=DEFAULT)
    args = p.parse_args()
    audit(args.root,args.out,args.runs)
    rates(args.root,args.out)
