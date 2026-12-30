"""Measure previously missing actions only. Never advance with the new label."""
from pathlib import Path
import argparse
import os
import json
import torch
from z_pilot_collect import Balance, Model, Coder, train_images, probe, sha, now, DEVICE, HERE
from z_pilot_eval import mapped

@torch.no_grad()
def collect(item, model, coder, db, index):
    start = now()
    x,core,box = db.read([item['name']])
    z = Balance(model.net,x,box,core.bool(),coder.tmp)
    assert len(z.frame)==item['base_bytes']
    q = z.q.clone()
    base = [x.item() for x in z.measure(q)]
    assert abs(base[0]-item['base_roi'])<1.e-4, (base[0],item['base_roi'])
    rows,extra,last,checked = {},0,0.,False
    for t,r in enumerate(item['rows']):
        assert r['step']==t and r['last']==last and 'truth' not in r
        if t==item['final_step']:
            target = q.clone()
            k,sign = r['zkeys'][item['final_candidate']].tolist()
            target.flatten()[k] += sign
            assert sha(z.pack(target))==item['sha256'], 'teacher parent replay mismatch'
            checked=True
        if mapped(r)>=0:
            assert r['valid'].sum().item()==144
            vals,n = probe(z,q,base,*[r[k].to(DEVICE) for k in ('keys','valid','zkeys','zval')])
            extra+=n
            rows[t]=vals.cpu()
        if r['choice']>=0:
            k,sign = r['zkeys'][r['choice']].tolist()
            q.flatten()[k]+=sign
            last = float(r['zval'][r['choice'],0])
    if item['final_step']<0:
        checked=sha(z.frame)==item['sha256']
    assert checked and z.n==extra+1
    return dict(index=index,name=item['name'],rows=rows,extra=extra,reused=len(rows)*144-extra,
                verified_replay=checked,seconds=now()-start)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('old',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    old,root=args.old,args.out
    assert __debug__ and DEVICE=='cuda'
    root.mkdir(exist_ok=True,parents=True)
    doc=json.loads((old/'raw/plan.json').read_text())
    hashes=json.loads((old/'fit/digests.json').read_text())
    assert sha(Path(__import__('z_pilot_collect').__file__).read_bytes())==doc['code_sha']
    for filename,d in doc['files'].items():
        assert sha((HERE/'src'/filename).read_bytes())==d
    assert str(torch.__version__)==doc['torch'] and torch.cuda.get_device_name()==doc['gpu']
    assert doc['steps']==16 and not doc['full_cap']
    meta=dict(pilot_sha=sha((old/'raw/plan.json').read_bytes()),script_sha=sha(Path(__file__).read_bytes()),gpu=doc['gpu'],
              torch=doc['torch'],states=223,reused=4474,new=27638)
    output=root/'plan.json'
    if output.exists():
        assert json.loads(output.read_text())==meta
    else:
        output.write_text(json.dumps(meta,indent=2))
    m=Model('L')
    coder,db=Coder(m),train_images()
    totals=[0,0,0]
    for i in range(16):
        filename=f'{i:02}.pt'
        src=old/'raw'/filename
        assert sha(src.read_bytes())==hashes[filename]
        prior=torch.load(src,map_location='cpu',weights_only=True)
        assert prior['fold']=='fit' and doc['names'][i]==['fit',prior['name']]
        path=root/filename
        if not path.exists():
            table=collect(prior,m,coder,db,i)
            tmp=path.with_suffix('.part')
            torch.save(table,tmp)
            os.replace(tmp,path)
        else:
            table=torch.load(path,map_location='cpu',weights_only=True)
        assert table['name']==prior['name'] and table['verified_replay']
        counts=[len(table['rows']),table['reused'],table['extra']]
        totals=[a+b for a,b in zip(totals,counts)]
        print('image',i+1,table['name'],'states/reused/new',counts,'seconds',round(table['seconds'],2),'totals',totals,flush=True)
    assert totals==[223,4474,27638]
    print('PASS all 16 teacher packet replays and 32112 candidate values',flush=True)


if __name__=='__main__':
    main()
