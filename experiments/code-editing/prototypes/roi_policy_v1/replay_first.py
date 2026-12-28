"""Offline positive control. Re-create ONLY the first 8 proposed G32 moves from
cached first-state probes. Full FTIC-L sampling stays separate."""
from pathlib import Path
import argparse,sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"src"))
import torch, zipfile,io, json,csv
from PIL import Image
import numpy as np
from collections import Counter
from hashlib import sha256
from impulse import SparseSupport,pad_support
from response_policy import ResponseActor, plan
from edit_world import observe
from template_world import bank,load_templates
from labels import groups,read_dev,digest,FROZEN_SHA
torch.set_num_threads(2)
parser=argparse.ArgumentParser()
parser.add_argument('--artifacts',type=Path,required=True,help='directory containing overnight-1227')
parser.add_argument('--cache',type=Path,required=True,help='directory containing bank/train and impulse/context')
parser.add_argument('--archive',type=Path,required=True,help='published.zip containing NUDT-SIRST.zip')
parser.add_argument('--split',type=Path,required=True)
parser.add_argument('--config',type=Path,required=True)
parser.add_argument('--reference',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
a=parser.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
art=a.artifacts
old=art/'overnight-1227'
cache=a.cache
zpath=a.archive
config=a.config
assert digest(config)==FROZEN_SHA
spec=next(e for e in json.loads(config.read_text()) if e['name']=='G32')
for k in ('weights','world_weights','templates'):
    assert digest(art/spec[k])==spec[k+'_sha256']
g=groups(a.split)
ref=read_dev(old/'path_G32/path.csv',a.reference)
actor=ResponseActor().eval().requires_grad_(False)
def read(p): return torch.load(p,weights_only=True,map_location='cpu')
actor.load_state_dict(read(art/spec['weights']))
templates=load_templates(art/spec['templates'],art/spec['world_weights'],'cpu')
images={}
with zipfile.ZipFile(zpath) as z, zipfile.ZipFile(io.BytesIO(z.read('NUDT-SIRST.zip'))) as db:
    for n in g['fit']+g['hold']:
        im=Image.open(io.BytesIO(db.read('images/'+n))).convert('RGB')
        u=np.array(im)
        assert u.shape==(256,256,3)
        images[n]=torch.from_numpy(u).permute(2,0,1).contiguous()
def recreate(name):
    stem=Path(name).stem+'.pt'
    a=read(cache/'bank/train'/stem)
    c=read(cache/'impulse/context'/stem)
    assert all(a[k].equal(c[k]) for k in ['ids','delta'])
    support=pad_support([SparseSupport(*(c[k] for k in SparseSupport._fields))])
    actions={k:a[k][None,:72] for k in ('ids','valid','delta','feature')}
    obs=bank(support,actions,c['correction'][None,:72],c['header'][None,:72],templates)
    obs.update(actions,**{k:a[k][None] for k in ('initial','area','base_rate')})
    logits=[]
    hook=actor.register_forward_hook(lambda m,i,out:logits.append(out[0,0].clone()))
    try:
        steps=plan(observe(obs,torch.arange(72)),actor,8)
    finally:
        hook.remove()
    assert len(steps)==len(logits)
    assert all(int(step.choice)==int(score.argmax()) for step,score in zip(steps,logits))
    choices=[int(step.choice)-1 for step in steps if step.choice.item()>0]
    roi=torch.zeros(65536,dtype=torch.bool)
    roi[c['pixel'][c['mask'][0].bool()]]=True
    assert roi.sum()==a['area'][0]
    idxs=a['ids'][choices]
    signs=a['delta'][choices]
    assert len(set(idxs.tolist()))==len(choices) and (signs.abs()==1).all()
    # Reverse the sign convention in action_bank.propose. No gradient,
    # chosen direction, cost change or teacher rank becomes a student input.
    stats=a['feature'][choices,1:5].clone()
    stats[:,:3]*=signs[:,None]
    old_q=stats[:,1]
    assert (stats[:,0].abs()<=.5).all() and stats.isfinite().all()
    assert old_q.round().equal(old_q)
    return dict(name=name,image=images[name],roi=roi.view(256,256),position=idxs,delta=signs.long(),
                original_values=old_q.long(),symbol_stats=stats,first_segment_stop=len(choices)<8,
                teacher_indices=torch.tensor(choices),teacher_scores=torch.stack(logits)[:len(choices),1:].clone())
with torch.inference_mode():
    summary={}
    for split in ['hold','fit']:
        results=[recreate(n)for n in g[split]]
        actions={x['name']:[[int(i),int(d)] for i,d in zip(x['position'],x['delta'])] for x in results}
        if split=='hold':
            trials=match=ims=0
            for n,gen in actions.items():
                rows=ref[n]['moves']
                size=min(8,len(rows),len(gen))
                pairs=[u==v for u,v in zip(gen,rows)]
                trials+=len(pairs);match+=sum(pairs)
                ims+=int(all(pairs) and size>0)
            assert trials==match==443 and ims==64
            print('historical matching',match,trials,ims,flush=True)
        summary[split]=dict(images=len(results),edits=sum(map(len,actions.values())),counts=dict(Counter(map(len,actions.values()))))
        print(split,summary[split],flush=True)
        torch.save(results,a.out/('first8_'+split+'.pt'))
        (a.out/('first8_'+split+'.json')).write_text(json.dumps(actions))
    (a.out/'first8_summary.json').write_text(json.dumps(summary,indent=2))
