"""Read-only cross-check of teacher decisions, labels and measured holdout choices."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from response_policy import ResponseActor

CODE = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def score(v):
    j,o,r = v.unbind(1)
    s = o+.075*r+.30*(r+2).relu()+1.8*(r-8).relu()
    torch.testing.assert_close(j,s,rtol=1e-6,atol=1e-6)
    return j


def digest_check(folder):
    raw,fit = folder/'raw',folder/'fit'
    doc = json.loads((raw/'plan.json').read_text())
    assert sha(CODE/'ops/z_pilot_collect.py') == doc['code_sha']
    for name,digest in doc['files'].items():
        assert sha(CODE/'src'/name)==digest
    ids = json.loads((CODE/'refs/split.json').read_text())['train']
    assert doc['names']==[['fit',n] for n in ids[:16]]+[['hold',n] for n in ids[583:591]]
    assert not set(ids[:16]+ids[583:591]) & set((CODE/'inputs/test.txt').read_text().splitlines())
    hashes = json.loads((fit/'digests.json').read_text())
    assert len(hashes)==24
    for name,digest in hashes.items():
        assert sha(raw/name)==digest
    return doc


@torch.no_grad()
def audit(folder,output):
    torch.set_num_threads(2)
    plan = digest_check(folder)
    net = ResponseActor()
    net.load_state_dict(torch.load(folder/'fit/student.pt',weights_only=True,map_location='cpu'))
    net.eval()
    meta = json.loads((folder/'fit/fit.json').read_text())
    assert meta['epochs']==40 and meta['seed']==122843
    with (folder/'fit/states.csv').open(encoding='utf-8-sig') as f:
        tab = list(csv.DictReader(f))
    total,kept,pools = 0,0,0
    perimage=[]
    for i,(fold,name) in enumerate(plan['names']):
        im = torch.load(folder/'raw'/f'{i:02}.pt',weights_only=True,map_location='cpu')
        assert (im['name'],im['fold'])==(name,fold) and im['bytes']<=im['base_bytes']
        assert 0<=im['tries']<=12
        count = len(im['rows'])
        used = set()
        repeated,intersection,probes,extras,opposite = 0,0,0,0,0
        first_missing,stall,last = None,0,0.
        independent = []
        for t,r in enumerate(im['rows']):
            log = tab[total]
            assert log['name']==name and int(log['step'])==t and r['step']==t
            assert r['last']==last and r['stall']==stall and stall<3
            total+=1
            z = score(r['zval'])
            assert len(z)==24 and r['x'].shape==(144,28)
            accept = z.min().item()<last-1.e-4
            a = z.argmin().item() if accept else -1
            assert a==r['choice']
            teacher_bank={tuple(k):v for k,v in zip(r['zkeys'].tolist(),z.tolist())}
            ms = r['valid']
            bank = {tuple(r['keys'][k].tolist()): k+1 for k in range(144) if ms[k]}
            assert len(bank)==ms.sum().item() and all(abs(s)==1 for _,s in bank)
            intersect = bank.keys() & teacher_bank.keys()
            intersection+=len(intersect)
            if accept:
                action = tuple(r['zkeys'][a].tolist())
                repeated += int(action[0] in used)
                used.add(action[0])
                mapped = bank.get(action,-1)
                if mapped<0:
                    opposite+=int((action[0],-action[1]) in bank)
                    if first_missing is None:
                        first_missing=t+1
            else:
                mapped = 0
            assert mapped==int(log['mapped'])
            kept += int(fold=='fit' and mapped>=0)
            logits = net(r['x'][None],ms[None])[0]
            act = int(logits.argmax())
            assert act==int(log['student_choice'])
            rank = int((logits>logits[mapped]).sum())+1 if mapped>=0 else 0
            if rank!=int(log['student_rank']):
                assert mapped>=0 and (logits==logits[mapped]).sum()>1
            if fold=='hold':
                probes+=len(bank)
                extras+=len(bank)-len(intersect)
                truth = r['truth']
                assert torch.isfinite(truth[ms]).all() and torch.isnan(truth[~ms]).all()
                for k in intersect:
                    assert float(truth[bank[k]-1,0])==teacher_bank[k]
                best = min(last,score(truth[ms]).min().item()) if bank else last
                idx = min([0]+list(bank.values()),key=lambda i:r['rule'][i-1].item() if i else 0.)
                assert int(log['proxy_choice'])==idx
                for meth,choice in [('student',act),('proxy',idx)]:
                    actual = float(truth[choice-1,0]) if choice else last
                    assert abs(float(log[meth+'_regret'])-(actual-best))<1e-6
                    assert abs(float(log[meth+'_gain'])-(last-actual))<1e-6
                independent.append(last-best)
            else:
                assert 'truth' not in r
            if accept:
                last,stall = z[a].item(),0
            else:
                stall+=1
        assert count in (0,16) or stall==3
        assert extras==im['extra']
        t,j = im['final_step'],im['final_candidate']
        off = False
        if t>=0:
            chosen = im['rows'][t]
            assert chosen['zval'][j,1]<0 and chosen['zval'][j,2]<=12
            off = chosen['choice']<0 or not torch.equal(chosen['zkeys'][chosen['choice']],chosen['zkeys'][j])
        else:
            assert im['bytes']==im['base_bytes']
        pools+=int(off)
        perimage.append(dict(name=name,fold=fold,steps=count,teacher_probes=count*24,
            unique_edited_coords=len(used),repeated=repeated,opposite=opposite,
            first_missing=first_missing,teacher_bank_overlap=intersection,
            hold_probes=probes,extra_probes=extras,off_path=off,tries=im['tries'],
            bytes_diff=im['bytes']-im['base_bytes'],sse_base=im['base_roi'],sse_final=im['roi']))
    assert len(tab)==total and kept==meta['kept']
    totals={}
    for scope in ('fit','hold','all'):
        rows = [r for r in perimage if scope=='all' or r['fold']==scope]
        totals[scope]={k:sum(r[k] for r in rows) for k in rows[0] if k not in
                       ('name','fold','first_missing')}
        totals[scope]['no_missing'] = sum(r['first_missing'] is None for r in rows)
        totals[scope]['n'] = len(rows)
    output.mkdir(exist_ok=True,parents=True)
    with (output/'audit_by_image.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(perimage[0]))
        writer.writeheader()
        writer.writerows(perimage)
    (output/'audit.json').write_text(json.dumps(totals,indent=2)+'\n')
    print('verified',total,'states,',kept,'supervised,',pools,'off-path final choices')
    print(json.dumps(totals,indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    audit(a.folder,a.output)
