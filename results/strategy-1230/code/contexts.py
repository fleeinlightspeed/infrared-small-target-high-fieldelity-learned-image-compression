"""Collect frozen FTIC-L main and hyper latents for reward measurement. Training split only."""
from pathlib import Path
import sys, time, hashlib, json
import torch
from base import Model, DEVICE
from action_bank import regions
from policy_data import partitions, train_images, train_labels, label
from seq_reinforce import prepare
from search import luma
from train_direct import digest

BANK=Path('serial-1229/clean_cache')
ROOT=Path('strategy-1230')
def load_names():
    names=json.loads((BANK/'config.json').read_text())['fit']
    assert names==partitions()['train'][:583] and len(set(names))==583
    assert set(names).isdisjoint(partitions()['test']+partitions()['val'])
    return names

def synth(net,h,q):
    corr=net.tca(h,q)[2]
    return luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))

def energies(y,x,masks):
    return ((y-x).square()[:,None]*masks).sum((2,3))

@torch.no_grad()
def main():
    assert __debug__ and DEVICE=='cuda' and not torch.backends.cudnn.allow_tf32
    assert not torch.backends.cuda.matmul.allow_tf32
    names=load_names()
    db=train_images()
    maskzip=train_labels(Path('overnight-1227/masks'))
    model=Model('L')
    net=model.net
    work=ROOT/'states'
    work.mkdir(exist_ok=True)
    started=time.monotonic()
    hashes=json.loads((BANK/'hashes.json').read_text())
    checks=[]
    for index,name in enumerate(names):
        rel='train/'+Path(name).stem+'.pt'
        assert digest(BANK/rel)==hashes[rel]
        ref=torch.load(BANK/rel,weights_only=True,map_location='cuda')
        valid=ref['valid']
        ids=ref['ids'][valid]
        assert ids.unique().numel()==ids.numel() and ref['delta'][valid].abs().eq(1).all()
        file=work/Path(rel).name
        if not file.exists():
            state,_,h=prepare(model,db,name)
            masks=torch.cat([regions(state),label(maskzip,name)],1).bool()
            x=luma(state.image)
            obj=dict(q=state.q,h=h,x=x,masks=masks)
            torch.save({k:v.cpu().contiguous() for k,v in obj.items()},file.with_suffix('.part'))
            file.with_suffix('.part').replace(file)
        else:
            obj=torch.load(file,weights_only=True,map_location='cuda')
        orig=energies(synth(net,obj['h'],obj['q']),obj['x'],obj['masks'])[0]
        cached=torch.cat([ref['initial'],ref['gt_initial']])
        torch.testing.assert_close(orig,cached,rtol=2e-5,atol=.001)
        checks.append(dict(name=name,valid=int(valid.sum()),hash=digest(file),
                           base_rel=float(((orig-cached).abs()/(cached+1)).max())))
        if index%32==0 or index==len(names)-1:
            print(index+1,name,'elapsed',round(time.monotonic()-started,1),flush=True)
    doc=dict(count=len(names),max_rel=max(a['base_rel'] for a in checks),
             bank=digest(BANK/'hashes.json'),files=checks)
    (ROOT/'contexts.json').write_text(json.dumps(doc,indent=1))
    print('verified',len(names),doc['max_rel'],flush=True)
if __name__=='__main__': main()
