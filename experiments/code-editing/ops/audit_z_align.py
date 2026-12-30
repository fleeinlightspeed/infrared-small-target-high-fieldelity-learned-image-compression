"""Independent replay and arithmetic checks. This script never calls the optimizer."""
from pathlib import Path
import argparse, csv, hashlib, json
from collections import Counter
import numpy as np
import torch
from response_policy import ResponseActor


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def data(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def check(a,b):
    assert abs(float(a)-float(b)) < 1e-6,(a,b)


@torch.no_grad()
def verify(root):
    new=root/'z-align'
    old=root/'z-pilot/result'
    assert (new/'train.status').read_text().strip()=='0'
    assert (new/'collect.status').read_text().strip()=='0'
    old_rows=table(old/'fit/states.csv')
    new_rows=table(new/'fit/states.csv')
    assert len(old_rows)==384 and len(new_rows)==351
    old_by={(r['name'],int(r['step'])):r for r in old_rows}
    expected=[(r['name'],int(r['step'])+1) for r in old_rows if r['fold']=='hold' or int(r['mapped'])>=0]
    assert expected==[(r['name'],int(r['step'])) for r in new_rows]
    log=json.loads((new/'fit/fit.json').read_text())
    ref=json.loads((old/'fit/fit.json').read_text())
    for key in ['seed','epochs','kept']:
        assert log[key]==ref[key]
    assert log['kept']==223 and log['no_op']==0 and len(log['losses'])==40
    for source,hashpath in [(old/'raw',old/'fit/digests.json'),(new/'values',new/'fit/values_sha.json')]:
        for k,h in json.loads(hashpath.read_text()).items():
            assert digest(source/k)==h
    model=ResponseActor()
    model.load_state_dict(data(new/'fit/student.pt'))
    model.eval()
    counts=Counter()
    perimg=[]
    j=0
    for i in range(24):
        filename=f'{i:02}.pt'
        raw=data(old/'raw'/filename)
        if i<16:
            more=data(new/'values'/filename)
            assert more['verified_replay'] and more['name']==raw['name']
            counts['packets']+=1
            counts['extra']+=more['extra']
        accum={}
        diffs=[]
        for t,s in enumerate(raw['rows']):
            orig=old_by[raw['name'],t]
            if i>=16 or int(orig['mapped'])>=0:
                r=new_rows[j]
                j+=1
                assert r['name']==raw['name'] and int(r['step'])==t+1
                assert int(r['old_choice'])==int(orig['student_choice'])
                values=more['rows'][t] if i<16 else s['truth']
                assert s['valid'].all() and len(values)==144
                obj,rate=values[:,1],values[:,2]
                expected_val=obj+.075*rate+.3*torch.relu(rate+2)+1.8*torch.relu(rate-8)
                torch.testing.assert_close(expected_val,values[:,0],rtol=1e-6,atol=1e-6)
                if i<16:
                    common={tuple(v):k for k,v in reversed(list(enumerate(s['zkeys'].tolist())))}
                    for index,key in enumerate(s['keys'].tolist()):
                        if tuple(key) in common:
                            assert torch.equal(s['zval'][common[tuple(key)]],values[index])
                            counts['reused']+=1
                gains=[0.]+[s['last']-float(v) for v in values[:,0]]
                optimum=max(gains)
                label=gains.index(optimum) if optimum>1e-4 else 0
                assert label==int(r['aligned_target'])
                assert int(r['old_target'])==int(orig['mapped'])
                counts[raw['fold']+'_changed_noop']+=int(label>0 and int(orig['mapped'])==0)
                counts[raw['fold']+'_no_op']+=int(label==0)
                counts[raw['fold']+'_states']+=1
                logits=model(s['x'][None],s['valid'][None])[0]
                predicted=int(logits.argmax())
                assert predicted==int(r['new_choice'])
                for which in ('old','new'):
                    pick=int(r[which+'_choice'])
                    check(gains[pick],r[which+'_gain'])
                    check(optimum-gains[pick],r[which+'_regret'])
                    if pick:
                        addr,sign=s['keys'][pick-1].tolist()
                        assert bool(accum.get(addr,0)*sign<0)==bool(int(r[which+'_undo']))
                if i>=16:
                    check(gains[int(r['old_choice'])],orig['student_gain'])
                    diffs.append(gains[predicted]-float(orig['student_gain']))
            if s['choice']>=0:
                addr,sign=s['zkeys'][s['choice']].tolist()
                accum[addr]=accum.get(addr,0)+sign
        if i>=16:
            assert len(diffs)==16
            perimg.append(float(np.mean(diffs)))
    assert j==351 and counts['reused']==4474 and counts['extra']==27638
    doc=json.loads((new/'fit/summary.json').read_text())
    check(np.mean(perimg),doc['hold']['delta'])
    assert counts['packets']==16 and counts['fit_states']==223
    agg=dict(counts)
    agg['per_image_delta']=perimg
    agg['n_improved']=sum(d>0 for d in perimg)
    agg['mean_delta']=float(np.mean(perimg))
    agg['median_delta']=float(np.median(perimg))
    agg['sha256_fit']={f.name:digest(f) for f in sorted((new/'fit').iterdir())}
    print(json.dumps(agg,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('results',type=Path)
    torch.set_num_threads(2)
    verify(p.parse_args().results)
