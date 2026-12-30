"""True round trips. Same locked R4, same byte cap, zero synthesis during all encoder calls."""
import argparse, json, os, sys, zipfile, time
from pathlib import Path
import torch
from base import Model,DEVICE,Images,HERE,sha
from pack import Coder
from dynamic_codec import Options
from dynamic_policy import DynamicActor
from dynamic_spatial import load_spatial
import dynamic_graph
from reduced_proxy import load_proxy
from reduced_delta import load_delta
from policy_data import partitions,train_images,train_labels,label
from policy_metrics import check_frame,score
from eval_reduced_dynamic import encode
from full_policy import FullActor,install_graph
from fit_cached import ARMS
from train_direct import digest

ROOT=Path('strategy-1230')
M=Path('serial-1229/runs/M07')
LOCK='40a5f6af9785a680cf4761508d5b7151398b6d3a76ebc6492d92bad036563a61'
def read(file):return json.loads(file.read_text())
def write(file,obj):
    p=file.with_suffix('.part')
    p.write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')
    p.replace(file)
def fail_if_synth(*args):
    raise RuntimeError('Encoder attempted to call the synthesis transform')
def arm_config(arm):
    if arm=='M07':
        file=M/'fit/final.pt'
        assert digest(file)==LOCK
        width,full=48,False
    else:
        file=ROOT/'runs'/arm/'fit/final.pt'
        cfg=read(file.parent/'config.json')
        assert cfg['updates']==3374 and cfg['seed']==1729 and digest(file)==digest(file.parent/'epoch_046.pt')
        width,full=cfg['width'],arm=='E2'
        assert width==(48 if arm=='E1' else ARMS[arm][0])
        assert cfg['actor']==('FullActor' if full else 'DynamicActor')
    return dict(arm=arm,weights=str(file),sha256=digest(file),width=width,full=full)
def lock(arms):
    assert digest(M/'manifest.json')=='505fed247f1f6fbfef670157a65d2d612fe20134509dd02a2a85ed8d06bda437'
    raw=next(r for r in read(M/'manifest.json') if r['name']=='R4')
    assert raw['weights_sha256']==LOCK
    job=read(M/'suite.json')[0]
    assert job['mode']=='roi' and job['observation']=='zero' and job['policy']=='R4' and job['stable_ties']
    for file,expected in [(raw[key],raw[key+'_sha256']) for key in ('templates','world_weights')]+[
                          (job['predictor'],job['sha256']),(job['refiner'],job['refiner_sha256'])]:
        assert digest(Path(file))==expected
    return dict(arms=[arm_config(k) for k in arms],options=raw,job=job)

def suite(config):
    raw,job=config['options'],config['job']
    template=load_spatial(raw['templates'],raw['world_weights'],DEVICE)
    opts=Options(**raw['config'])
    assert opts.rounds==4 and opts.steps==32 and opts.spatial and opts.mode=='dynamic'
    proxies={job['predictor']:load_proxy(job['predictor'],DEVICE),job['refiner']:load_delta(job['refiner'],DEVICE)}
    graph=install_graph(dynamic_graph)
    results={}
    for plan in config['arms']:
        actor=(FullActor if plan['full'] else DynamicActor)(width=plan['width'])
        assert digest(Path(plan['weights']))==plan['sha256']
        actor.load_state_dict(torch.load(plan['weights'],weights_only=True,map_location='cpu'),strict=True)
        actor.to(DEVICE).requires_grad_(False).eval()
        arm=plan['arm']
        results[arm]=({'R4':(graph(actor),opts,template)},[dict(job,name=arm)],proxies)
    return results
def sources():
    return {p.name:digest(p) for p in [Path(__file__),*[Path(sys.modules[k].__file__) for k in
            ('dynamic_graph','full_policy','eval_reduced_dynamic','dynamic_policy','dynamic_codec',
             'policy_metrics','dynamic_spatial','base','pack','reduced_roi','reduced_dynamic',
             'response_policy','edit_world','dynamic_geometry','reduced_proxy','reduced_delta','reduced_gain')
            if k in sys.modules]]}

@torch.no_grad()
def run_split(model,policies,which,split,out,config,resume=False):
    assert __debug__ and not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
    native=split in ('ir_test','si_val')
    if native:
        from strategy_native import get_external
        from dynamic_geometry import NativeCoder
        from external_dynamic import external_label
        db,labels,names,inventory=get_external(split)
        gt_loader=external_label
        coder=NativeCoder(model)
    else:
        sp=partitions()
        assert set(sp['train'][:583]).isdisjoint(sp['train'][583:]+sp['test'])
        if split=='test':
            db,labels,names=Images(),zipfile.ZipFile(HERE/'inputs/gt.zip'),sp['test']
        else:
            assert split=='hold'
            db,labels,names=train_images(),train_labels(Path('overnight-1227/masks')),sp['train'][583:]
        gt_loader=label
        inventory={'size':256,'origin':'NUDT-SIRST 1_1'}
        coder=Coder(model)
    dest=out/split
    dest.mkdir(exist_ok=resume)
    frames=dest/'frames'
    frames.mkdir(exist_ok=resume)
    cfg=dict(freeze=digest(out/'freeze.json'),names=names,arms=which,split=split,inputs=inventory,
             sources=sources(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if native:cfg['sources']['strategy_native.py']=digest(Path(sys.modules['strategy_native'].__file__))
    if (dest/'config.json').exists():assert read(dest/'config.json')==cfg
    else:write(dest/'config.json',cfg)

    def forward(arm,args,i):
        pol,jobs,proxy=policies[arm]
        hook=model.net.g_s.register_forward_pre_hook(fail_if_synth)
        try:
            if native:
                from strategy_native import encode_external
                outputs,z=encode_external(model,coder,pol,*args,i,jobs,proxy)
            else:
                outputs,z=encode(model,coder,pol,*args,i,jobs,proxy,True)
        finally:hook.remove()
        assert list(outputs)==['L',arm]
        packet,q,stats=outputs[arm]
        assert stats['reconstructions']==0 and not stats.get('measured_guard',False)
        assert stats['passes']<=4 and stats['decisions']<=8*stats['passes']
        assert len(packet)<=len(outputs['L'][0])
        stats['policy_forwards']=stats['passes']*(8 if arm=='E2' else 1)
        stats['useful_forwards']=stats['decisions'] if arm=='E2' else stats['passes']
        return outputs,z

    for arm in which:
        example=db.read(names[:1])
        forward(arm,example,0)
        forward(arm,example,0)
    print('warm',split,which,flush=True)
    rows=[]
    begin=time.monotonic()
    for i,name in enumerate(names):
        cp=frames/f'{i:04d}.json'
        if cp.exists():
            group=read(cp)
            assert [v['method'] for v in group]==['L']+which
            for v in group:
                file=frames/f"{i:04d}_{v['method']}.flx"
                assert v['name']==name and file.stat().st_size==v['size'] and digest(file)==v['sha']
            rows.extend(group)
            continue
        img=db.read([name])
        states={}
        offset=i%len(which)
        for arm in which[offset:]+which[:offset]:
            outputs,z=forward(arm,img,i)
            if not states:
                states['L']=outputs['L']
                hyper=z
            else:
                assert z.equal(hyper) and outputs['L'][0]==states['L'][0] and outputs['L'][1].equal(states['L'][1])
            states[arm]=outputs[arm]
        # All encoder calls complete before the GT mask is read. Decode every distinct file.
        gt=gt_loader(labels,name)
        group=[]
        cache={}
        for key in ['L']+which:
            packet,q,info=states[key]
            if packet not in cache:
                cache[packet]=(q,check_frame(coder,packet,q,hyper))
            expected,rec=cache[packet]
            assert expected.equal(q)
            delta=q-states['L'][1]
            edits=int(delta.ne(0).sum())
            assert edits<=32 and delta.abs().max()<=1
            row=score(name,key,img[0],img[1],gt,packet,rec,edits)
            row.update(info)
            if key!='L':
                if row['reason']=='accepted':assert row['trial_bytes']==row['size']
                else:assert packet==states['L'][0]
            group.append(row)
            (frames/f'{i:04d}_{key}.flx').write_bytes(packet)
        write(cp,group)
        rows.extend(group)
        if i==0 or (i+1)%32==0 or i+1==len(names):
            print(split,i+1,'/',len(names),'seconds',round(time.monotonic()-begin,1),flush=True)
    write(dest/'rows.json',rows)
    for arm in which:
        import math
        total=lambda m:sum(x['sse'] for x in rows if x['method']==m)
        print(split,arm,'gain',10*math.log10(total('L')/total(arm)),flush=True)

@torch.no_grad()
def main(arm,out,resume=False):
    assert __debug__ and DEVICE=='cuda'
    # One evaluation per completed arm. M07 rerun on hold for balanced timing and bit-for-bit checks.
    sets={'hold':['M07',arm],'test':[arm]}
    if arm.startswith('E3'):
        for ext in ('ir_test','si_val'):
            sets[ext]=['M07',arm] if arm=='E3W' else [arm]
    cfg=lock(['M07',arm])
    cfg['sets']=sets
    cfg['code']=digest(Path(__file__))
    if (out/'freeze.json').exists():assert resume and read(out/'freeze.json')==cfg
    else:write(out/'freeze.json',cfg)
    assert read(out/'freeze.json')==cfg
    model=Model('L')
    policies=suite(cfg)
    for split,which in sets.items():
        run_split(model,policies,which,split,out,cfg,resume)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=['E1',*ARMS],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    main(**vars(p.parse_args()))
