"""Recompute all aggregate packet-level results, checking headers, hashes and actions."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def load(path):
    return json.loads(path.read_text())


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def bootstrap(x,y):
    i=np.random.default_rng(20261227).integers(len(x),size=(10000,len(x)))
    a=np.asarray(x,dtype=float)
    b=np.asarray(y,dtype=float)
    return np.percentile(10*np.log10(a[i].sum(1)/b[i].sum(1)),[2.5,97.5]).tolist()


def report(folder,ref,roster):
    cfg=load(folder/'config.json')
    summary=load(folder/'summary.json')
    names=cfg['names']
    group=cfg['group']
    assert set(names)=={n for n,row in ref.items() if row['group']==group}
    for tag,h in cfg['weights'].items():
        assert h==roster[tag]['sha']
    detail=load(folder/'rows.json')
    assert len(detail)==len(names)*(1+len(cfg['variants']))
    index={}
    for r in detail:
        n,m=r['name'],r['method']
        assert n in names and (m,n) not in index
        f=folder/'frames'/(Path(n).stem+'_'+m+'.flx')
        assert f.read_bytes()[:4]==b'FLX1' and sha(f)==r['sha'] and f.stat().st_size==r['size']
        index[m,n]=r
        if m=='L':
            assert r['sha']==ref[n]['original_sha'] and r['size']==ref[n]['base_size']
            continue
        assert m in cfg['variants']
        baseline=index['L',n]
        cap=int(m.split('_')[1])
        acts=r['action_list']
        assert r['attempted']==len(acts)==len(set(i for i,d in acts))<=cap<=32
        assert all(abs(d)==1 and 0<=i<81920 for i,d in acts)
        rejected=r['trial_bytes']>baseline['size']
        assert rejected==(r['reason']=='bytes') and r['size']<=baseline['size']
        assert r['edits']==(0 if rejected else len(acts))
        assert r['sha']==(baseline['sha'] if rejected else r['trial_sha'])
        assert r['size']==(baseline['size'] if rejected else r['trial_bytes'])
    rows=[]
    for variant in cfg['variants']:
        tag,steps=variant.split('_')
        base=[index['L',n] for n in names]
        measured=[index[variant,n] for n in names]
        def gain(a,b):
            return 10*math.log10(sum(r[a] for r in base)/sum(r[b] for r in measured))
        x=[r['sse'] for r in base]
        y=[r['sse'] for r in measured]
        low,high=bootstrap(x,y)
        target=gain('sse','sse')
        trial=gain('sse','trial_sse')
        bg=gain('bg','bg')
        assert abs(target-summary[variant]['gain'])<1.e-8
        assert abs(trial-summary[variant]['trial_gain'])<1.e-8
        assert abs(bg-summary[variant]['bg_delta'])<1.e-8
        common=sum(len(set(map(tuple,r['action_list'])) &
                       set(map(tuple,ref[r['name']]['moves']))) for r in measured)
        rows.append(dict(group=group,model=tag,cap=int(steps),images=len(names),
                    gain_db=target,low=low,high=high,bg_db=bg,trial_db=trial,
                    pred_gain_db=gain('pred_sse','pred_sse'),bytes=sum(r['size'] for r in measured),
                    delta_bytes=sum(r['size']-u['size'] for r,u in zip(measured,base)),
                    oversized=sum(r['size']>u['size'] for r,u in zip(measured,base)),
                    fallback=sum(r['reason']=='bytes' for r in measured),
                    better=sum(b<a for a,b in zip(x,y)),worse=sum(b>a for a,b in zip(x,y)),
                    plus2=sum(b<=a*10**(-.2) for a,b in zip(x,y)),
                    proposed=sum(r['attempted'] for r in measured),sent=sum(r['edits'] for r in measured),
                    overlap=common,ms=sum(r['rollout'] for r in measured)*1000/len(names)))
    return rows,len(detail)


def main(root,output):
    ref=load(root/'encoded/labels.json')
    plan=load(root/'evaluation.json')
    roster=plan['models']
    for tag,r in roster.items():
        file=root/r['file']
        assert sha(file)==r['sha']
        if tag=='T2':
            continue
        d=file.parent
        chosen=load(d/'chosen.json')
        log=[json.loads(row) for row in (d/'progress.jsonl').read_text().splitlines()]
        meta=load(d/'config.json')
        assert [z['epoch'] for z in log]==list(range(meta['args']['epochs']+1))
        if meta['arch']['kind']=='prefix':
            assert chosen==min(log[1:],key=lambda z:z['val'])
            assert meta['base']==roster['A' if tag=='AP' else 'R']['sha']
        else:
            assert chosen==min(log[1:],key=lambda z:z['expert']['nll'])
        assert all(ref[n]['group']=='fit' for n in meta['train_names'])
        assert all(ref[n]['group']=='val' for n in meta['val_names'])
        assert set(meta['train_names']).isdisjoint(meta['val_names'])
    records=0
    result=[]
    for key in plan['folders']:
        rows,total=report(root/key,ref,roster)
        records+=total
        result+=rows
    assert len({(r['group'],r['model'],r['cap']) for r in result})==len(result)
    with output.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result[0].keys())
        w.writeheader()
        w.writerows(result)
    print('Checked',records,'file records,',len(result),'comparisons, oversized',sum(r['oversized'] for r in result))
    for r in result:
        if r['cap'] in (16,32):
            print(r['group'],r['model'],r['cap'],round(r['gain_db'],4),r['delta_bytes'],r['fallback'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    main(args.root,args.output)
