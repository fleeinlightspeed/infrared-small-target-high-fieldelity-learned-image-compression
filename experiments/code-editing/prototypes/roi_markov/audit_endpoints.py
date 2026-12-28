"""Independent replay of G32's stopping target and the frozen prefix constraint."""
from pathlib import Path
import argparse
import json
import torch
from markov import from_checkpoint
from labels import digest,FROZEN_SHA


def selection(length,points,errors,bits):
    score=errors[:,0]*.8+errors[:,1]*.18+errors[:,2]*.02
    feasible=[]
    for j,t in enumerate(points[1:],1):
        if errors[j,3]<=errors[0,3]*1.01 and score[j]<score[0]:
            feasible.append(j)
        if t>=length:
            break
    if not feasible:
        return 0
    safe=[j for j in feasible if bits[j]-bits[0]<=-3]
    j=min(safe or feasible,key=lambda i:float(score[i]))
    return min(length,points[j])


def run(root,control=False):
    tag,stage,gate,extra=('A','aoffline','stopA','A') if control else ('R','align2','stop','')
    scored='AP' if control else 'P'
    torch.set_num_threads(2)
    labels=json.loads((root/'encoded/labels.json').read_text())
    prefix=root/('endpoints'+extra)
    meta=json.loads((prefix/'manifest.json').read_text())
    done=json.loads((prefix/'complete.json').read_text())
    assert meta['student']==digest(root/stage/'chosen.pt') and meta['config']==FROZEN_SHA
    assert digest(root/'encoded/labels.json')==meta['labels']
    active=from_checkpoint(root/gate/'chosen.pt')
    orig=from_checkpoint(root/stage/'chosen.pt')
    assert all(torch.equal(t,active.base.state_dict()[k]) for k,t in orig.state_dict().items())
    report={}
    for group in ['val','fit']:
        source=prefix/(group+'.pt')
        assert digest(source)==done[group]['sha']
        d=torch.load(source,weights_only=True,map_location='cpu')
        assert set(d['names'])=={n for n,k in labels.items() if k['group']==group and k['moves']}
        assert len(d['names'])==len(d['errors'])==len(d['target'])
        with torch.inference_mode():
            logits=active.head(d['input'])
        length=torch.minimum(d['length'],torch.where(logits>=0,torch.arange(32),32).amin(1))
        for i,name in enumerate(d['names']):
            n=int(d['length'][i])
            assert n==int(d['moves'][i,:,1].ne(0).sum())
            chosen=selection(n,meta['points'],d['errors'][i],d['bits'][i])
            assert chosen==int(d['target'][i]),(name,chosen,int(d['target'][i]))
        report[group]=dict(images=len(length),teacher_mean=float(d['target'].float().mean()),
                          policy_mean=float(length.float().mean()),mae=float((length-d['target']).abs().float().mean()),
                          no_edit=int((length==0).sum()))
        if group=='val':
            assert abs(report[group]['policy_mean']-json.loads((root/gate/'chosen.json').read_text())['mean'])<1.e-6
            names=d['names']
            v0={r['name']:r for r in json.loads((root/f'val{tag}_out/rows.json').read_text()) if r['method']==tag+'_32'}
            v1={r['name']:r for r in json.loads((root/f'val{scored}_out/rows.json').read_text()) if r['method']==scored+'_32'}
            assert all(v0[n]['action_list']==d['moves'][i,:int(d['length'][i])].tolist() for i,n in enumerate(names))
            assert all(v1[n]['attempted']==int(length[i]) for i,n in enumerate(names))
    folders=[('val',f'val{tag}_out',f'val{scored}_out')]
    folders.append(('hold','holdState_out','holdAP_out') if control else ('hold','holdRound_out','holdRound_out'))
    for g,rdir,pdir in folders:
        if not (root/rdir/'rows.json').exists() or not (root/pdir/'rows.json').exists():
            continue
        def load(folder,k):
            entries=json.loads((root/folder/'rows.json').read_text())
            return {(r['name'],r['method'].split('_')[1]):r['action_list'] for r in entries
                    if r['method'].startswith(k+'_')}
        before,after=load(rdir,tag),load(pdir,scored)
        assert before.keys()==after.keys() and before
        assert all(v==before[k][:len(v)] for k,v in after.items())
        report['prefix_'+g]=dict(checked=len(after),earlier=sum(len(v)<len(before[k]) for k,v in after.items()))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    a=p.parse_args()
    out=run(a.root)
    if (a.root/'stopA/chosen.pt').exists():
        out['posthoc']=run(a.root,control=True)
    (a.root/'audit_endpoints.json').write_text(json.dumps(out,indent=2))
    print(out)
