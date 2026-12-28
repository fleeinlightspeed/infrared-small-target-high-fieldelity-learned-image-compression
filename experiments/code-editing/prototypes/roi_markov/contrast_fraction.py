"""Post-hoc held-out controls only. No test data, fitting or model selection.

Cross frozen STOP heads with frozen action networks. In a separate control,
force each saved epoch-12 and epoch-30 action network to perform exactly the
number of edits that the old P policy made on the same image, always cap 32.
Reconstruct only after paths and file lengths are fixed. The forced control
reports only raw reconstruction quality before the byte guard.
"""
import argparse
import json
from pathlib import Path

import torch
from prefix_fraction import (DEVICE, Model, Coder, read, digest, now, luma, train_images, label,
                             train_labels, sha, Inputs, from_checkpoint, unpack)
from halt import features


def transfer(actor, heads, inp):
    scene=actor.prepare(inp)
    q=scene.q0
    moves=[]
    lengths={}
    for j in range(32):
        pred,now_at=actor.predict_state(scene,q,32)
        z=features(scene,q,32,pred,now_at)
        top,which=pred.logits.flatten(1).max(1)
        assert top.isfinite().item()
        for tag,head in heads.items():
            if tag not in lengths and (not scene.local.any().item() or pred.stop.item()>=0 or head(z).item()>=0):
                lengths[tag]=j
        if len(lengths)==len(heads):
            break
        action=unpack(which)
        i,d=int(action.index[0]),int(action.delta[0])
        q=q.clone().contiguous()
        q.view(-1)[i]+=d
        moves.append([i,d])
    return {t:moves[:lengths.get(t,32)] for t in heads}


def forced(actor,inp,n):
    scene=actor.prepare(inp)
    q=scene.q0
    moves=[]
    for j in range(n):
        action=unpack(actor.predict(scene,q,32).logits.flatten(1).argmax(1))
        i,d=int(action.index[0]),int(action.delta[0])
        q=q.clone().contiguous()
        q.view(-1)[i]+=d
        moves.append([i,d])
    return moves


@torch.no_grad()
def run(work,base):
    lock=read(work/'frozen_selection.json')
    assert lock['primary']=='R05' and lock['final']=='R06'
    tags=['P',lock['primary'],lock['final']]
    data={(r['name'],r['method']):r for r in read(work/'hold/rows.json')}
    names=read(work/'hold/config.json')['names']
    assert len(names)==64
    heads={}
    models={}
    fixed={}
    out=dict(script=digest(Path(__file__)),selection=digest(work/'frozen_selection.json'),
             actors={},images=[])
    for tag in tags:
        path=(base if tag=='P' else work/tag)/'stop/chosen.pt'
        assert digest(path)==lock['checkpoints'][tag]
        policy=from_checkpoint(path,DEVICE)
        models[tag]=policy.base
        heads[tag]=policy.head
    for tag in ('R04','R05','R06'):
        for ep in (12,30):
            key=tag+'_'+str(ep)
            f=work/tag/'action'/('epoch_%03d.pt'%ep)
            fixed[key]=from_checkpoint(f,DEVICE)
            out['actors'][key]=digest(f)
    model=Model('L')
    coder=Coder(model)
    db,masks=train_images(),train_labels(Path('overnight-1227/masks'))
    start=now()
    for k,name in enumerate(names):
        x,core,box=db.read([name])
        y,z=model.enc(x,box)
        q0,r=y.round(),z.round()
        base_packet=coder.encode(q0,r)
        assert sha(base_packet)==data[name,'L']['sha']
        h=r+model.med
        mu,sigma,_=model.net.tca(torch.cat((model.net.h_mean_s(h),model.net.h_scale_s(h)),dim=1),q0)
        inp=Inputs(x,core,y,q0,mu,sigma)
        old_n=data[name,'P_32']['attempted']
        image=dict(name=name,reference_bytes=len(base_packet),base_sse=data[name,'L']['sse'],
                   crosses={},fixed={})
        latents={}
        def updated(actions):
            key=tuple(sorted(map(tuple,actions)))
            if key not in latents:
                q=q0.clone().contiguous()
                for i,d in actions:
                    assert q.view(-1)[i]==q0.flatten()[i]
                    q.view(-1)[i]+=d
                latents[key]=q
            return key
        packets={}
        for tag,actor in models.items():
            paths=transfer(actor,heads,inp)
            ref=data[name,tag+'_32']
            assert paths[tag]==ref['action_list']
            for head,actions in paths.items():
                key=updated(actions)
                if key not in packets:
                    packets[key]=coder.encode(latents[key],r)
                packet=packets[key]
                if head==tag:
                    assert sha(packet)==ref['trial_sha']
                image['crosses'][tag+'_'+head]=dict(path=actions,trial_bytes=len(packet),
                    trial_sha=sha(packet),fallback=len(packet)>len(base_packet))
        for key,actor in fixed.items():
            edits=forced(actor,inp,old_n)
            image['fixed'][key]=dict(path=edits)
            updated(edits)
        # No reference annotation has been inspected before this point.
        gt=label(masks,name)[0,0].bool().cpu().numpy()
        truth=luma(x)[0].double()
        measured={}
        for key,q in latents.items():
            rec=model.run(q,r)[0]
            error=(truth-luma(rec)[0].double()).square().cpu().numpy()
            measured[key]=float(error[gt].sum())
        for group in ('crosses','fixed'):
            for pair,row in image[group].items():
                raw=measured[updated(row['path'])]
                row['trial_sse']=raw
                if group=='crosses':
                    row['sse']=image['base_sse'] if row['fallback'] else raw
                    a,b=pair.split('_')
                    if a==b:
                        assert abs(row['sse']-data[name,a+'_32']['sse'])<1.e-4
                        assert abs(raw-data[name,a+'_32']['trial_sse'])<1.e-4
        out['images'].append(image)
        if k==0 or (k+1)%8==0:
            print(k+1,len(names),round(now()-start,2),flush=True)
    (work/'contrast.json').write_text(json.dumps(out,allow_nan=False))
    print('checked 3 original policies x 64 images')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    args=p.parse_args()
    run(args.work,args.base)
