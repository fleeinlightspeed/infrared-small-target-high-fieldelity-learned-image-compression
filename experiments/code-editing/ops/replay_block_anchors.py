"""Post-hoc error decomposition on frozen development edits. Makes no policy decisions."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from action_bank import regions
from audit_block_grpo import digest,load,close
from base import DEVICE,Model,sha
from block_data import split
from block_feedback import measure
from dynamic_codec import load_manifest,make_scene
from eval_block_grpo import load_checked,values
from pack import Coder
from policy_data import label,train_images,train_labels
from reduced_delta import load_delta
from reduced_proxy import load_proxy
from search import luma


def both(tensor,gt,masks,prefix):
    a,b=values(tensor,gt,masks)
    return {prefix+'_gt':a,prefix+'_roi':b}


@torch.no_grad()
def run(args):
    meta=load(args.folder/'config.json')
    assert meta['split']=='dev'
    folds=split()
    if args.pilot:
        assert meta['names']==folds['hold'][:8]
    else:
        assert meta['names']==folds['hold']+folds['val']
    assert meta['config']==load(args.config)
    rowfile=args.folder/'rows.json'
    assert digest(rowfile)==load(args.folder/'audit.json')['rows']
    rows={(r['name'],r['method']):r for r in load(rowfile)}
    jobs={j['name']:j for j in meta['jobs']}
    branches=['A0'] if args.pilot else ['A0','B3']
    cache={}
    proxy=load_checked(jobs['A0'],'predictor',load_proxy,cache)
    delta={k:load_checked(jobs[k],'refiner',load_delta,cache) for k in branches}
    for k in branches:
        assert jobs[k]['sha256']==jobs['A0']['sha256']
    _,_,templates=load_manifest(args.config,Path.cwd(),'R4')['R4']
    model=Model('L')
    coder=Coder(model)
    db=train_images()
    masks_file=train_labels('overnight-1227/masks')
    out=[]
    for i,n in enumerate(meta['names']):
        base=rows[n,'L']
        scene=make_scene(model,coder,*db.read([n]),reuse=True)
        assert sha(scene.packet)==base['sha']
        state=scene.state
        x=luma(state.image)
        gt=label(masks_file,n)
        masks=regions(state)
        true0=measure(model.net,state.q,scene.corr,x)
        estimated0=proxy(scene,templates[0])
        base_scores=both(true0,gt,masks,'L')
        close(base_scores['L_gt'],base['sse'],.0003)
        close(base_scores['L_roi'],base['roi_sse'],.0003)
        for k in branches:
            for b in rows[n,k]['blocks']:
                if 'end_target' not in b:
                    continue
                q=state.q.clone()
                changes=b['cumulative_edits']
                indices,signs=zip(*changes)
                assert len(indices)==len(set(indices))==b['kept_at_endpoint']
                q.flatten()[list(indices)]+=q.new_tensor(signs)
                assert int(q.ne(state.q).sum())==len(indices)
                _,_,corr=model.net.tca(scene.h,q)
                actual=measure(model.net,q,corr,x)
                target,actual_roi=values(actual,gt,masks)
                close([target,actual_roi],[b['end_target'],b['end_roi']],.0003)
                for origin,initial in [('estimated',estimated0),('observed',true0)]:
                    anchor=state.q,scene.corr,initial
                    pre=initial-true0
                    for ref,refiner in delta.items():
                        pred,var=refiner(anchor,scene,x,q,corr,templates)
                        change=(pred-initial)-(actual-true0)
                        total=pred-actual
                        assert var.min()>=0 and torch.isfinite(var).all()
                        fields={**base_scores,**both(pre,gt,masks,'initial'),
                                **both(total,gt,masks,'total'),**both(change,gt,masks,'change')}
                        row=dict(name=n,branch=k,block=b['block'],edits=len(changes),
                                 origin=origin,refiner=ref,**fields)
                        for target_name in ['gt','roi']:
                            field='_'+target_name
                            row['cross'+field]=fields['total'+field]-fields['initial'+field]-fields['change'+field]
                        if origin=='estimated' and ref==k:
                            for key,old in [('total','drift'),('initial','initial_error'),('change','change_error')]:
                                for suffix in ('_gt','_roi'):
                                    close(fields[key+suffix],b[old+suffix],.003)
                        out.append(row)
        if (i+1)%8==0:
            print(i+1,len(meta['names']),len(out),'controlled measurements',flush=True)
    result=dict(source=digest(Path(__file__)),frozen_rows=digest(rowfile),
           dev_names=meta['names'],pilot=args.pilot,observations=out)
    args.out.mkdir(exist_ok=False,parents=True)
    (args.out/'measurements.json').write_text(json.dumps(result,allow_nan=False))
    print(len(out),'measurements, no changes to transmitted files')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('config',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--pilot',action='store_true')
    run(p.parse_args())
