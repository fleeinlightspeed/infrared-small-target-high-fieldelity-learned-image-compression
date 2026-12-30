"""Local integrity & synthetic CPU tests of the isolated encoder source.

Does not use a backbone. This is never a coding test or an image-quality experiment.
Usage from results/serial-1229: PYTHONPATH="$PWD/encoder/src" python3 -P code/encoder_cpu.py
"""
import os,sys,json,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
N=Path(__file__).resolve().parents[1]
pkg=N/'encoder'
def read(p):return json.loads(p.read_text())
def file_hash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def integrity():
    checked=set()
    for row in (pkg/'SHA256SUMS').read_text().splitlines():
        h,path=row.split('  ')
        assert (pkg/path).is_relative_to(pkg) and '..' not in Path(path).parts and h==file_hash(pkg/path)
        assert path not in checked
        checked.add(path)
    actual={str(p.relative_to(pkg)) for p in pkg.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts}
    assert checked==actual
    assert (pkg/'src/deploy.py').read_bytes()==(N/'code/deploy.py').read_bytes()
    data=[]
    plans=sorted((pkg/'plans').iterdir());assert [x.name for x in plans]==sorted("E00 E03 E04 D03 U04 D05 D06 D08 T01 U08 M07 I01 I03 I04 I06 H01 H02 P01 G01 G02 G03 G04 G05 G06".split())
    assets=set()
    for folder in plans:
        arm=folder.name
        config=read(N/'runs'/arm/'hold/config.json')
        [policy]=read(folder/'manifest.json')
        [job]=read(folder/'suite.json')
        [base_job]=config['jobs']
        base_policy=next(s for s in config['config'] if s['name']==job['policy'])
        assert job['name']==arm and job['mode']=='roi' and job['observation']=='zero'
        assert job['stable_ties'] and config['fast']
        for base,edit,keys in [(base_job,job,['predictor','refiner']),(base_policy,policy,['templates','weights','world_weights'])]:
            assert set(base)==set(edit)
            for k,v in base.items():
                if k in keys:
                    digest=edit['sha256' if k=='predictor' else k+'_sha256']
                    assert digest==file_hash(pkg/edit[k])
                    assets.add(edit[k])
                else:assert edit[k]==v,(arm,k)
        scripts=[key for key in config['sources'] if (pkg/'src'/key).is_file()]
        for key in scripts:assert file_hash(pkg/'src'/key)==config['sources'][key],(arm,key)
        data.append(dict(arm=arm,source_checks=len(scripts),mode=policy['config']['mode'],profile=job['policy'],
                    prediction=job['sha256'],delta=job.get('refiner_sha256'),actor=policy.get('weights_sha256')))
    assert assets=={str(p.relative_to(pkg)) for p in (pkg/'assets').glob('*.pt')}
    return dict(files=len(checked),distinct_weights=len(assets),plans=data)
if not __debug__:raise RuntimeError('Assertions required')
stats=integrity()
import torch
import numpy as np
import deploy,runtime,base,pack
from search import luma
from dynamic_infer import from_mask
from dynamic_codec import load_manifest
from dynamic_rounds import one_block
from dynamic_graph import unpack
from reduced_proxy import load_proxy
from reduced_delta import load_delta
from edit_world import Field,Observation
assert all(Path(m.__file__).resolve().parent==pkg/'src' for m in (deploy,runtime,base,pack))
assert base.DEVICE=='cpu'
def cases():
    for side in [0,1,2]:
        n=144
        valid=torch.full((1,n),side!=0,dtype=torch.bool)
        if side==1:valid[:,2:]=False
        initial=torch.tensor([[80.,1400.,30000.,150000.]])
        first=torch.randn(1,4,n)*3-.45
        cross=torch.eye(n)[None,:,None,:].expand(1,n,4,n).clone()
        f=Field(initial,first,cross)
        obs=Observation(f,torch.randn(1,n,12),valid,torch.randn(1,n),
                 torch.tensor([40.]),torch.tensor([[16.,300.,12000.,65536.]]),
                 torch.arange(n)[None],torch.ones(1,n))
        yield obs,torch.zeros(1,1)+2*side-1
def test_actor(actor,opts):
    torch.manual_seed(1229)
    m=actor if opts.mode=='dynamic' else runtime.Step(actor).eval()
    checks=0
    for obs,bits in cases():
        period=opts.steps//opts.rounds
        ref,_=one_block(obs,actor,opts.mode,period,bits)
        got=unpack(runtime.padded(m,obs,period,bits))
        assert len(got)>=len(ref) and len(got)<=period
        assert all(all(torch.equal(x,y) for x,y in zip(a,b)) for a,b in zip(ref,got))
        # A fully exhausted action mask can give one extra, inert STOP in the padded version.
        for row in got[len(ref):]:
            assert row.choice.item()==0 and torch.equal(row.error,ref[-1].error) and torch.equal(row.spent,ref[-1].spent)
        checks+=1
    return checks
def test_predictor(job,tmpl):
    torch.manual_seed(1229)
    mask=np.zeros((256,256),dtype=np.uint8);mask[100:105,120:125]=255
    core,box=from_mask(mask)
    y=torch.randn(1,320,16,16)*.5
    s=NS(y=y,q=y.round(),mu=y*.8,sigma=torch.ones_like(y)*.7,
        image=torch.rand(1,3,256,256),core=core,box=box)
    scene=NS(state=s,corr=torch.zeros_like(y))
    predict=load_proxy(pkg/job['predictor'],'cpu')
    e=predict(scene,tmpl[0])
    assert e.shape==(1,256,256) and e.isfinite().all() and e.abs().sum()>0
    if 'refiner' in job:
        delta=load_delta(pkg/job['refiner'],'cpu')
        q=s.q.clone();q[0,11,3,4]+=1
        p,v=delta((s.q,scene.corr,e),scene,luma(s.image),q,scene.corr,tmpl)
        assert p.shape==v.shape==e.shape and v.min()>=0 and p.isfinite().all() and v.isfinite().all()
    return True
with torch.no_grad():
    for row in stats['plans']:
        folder=pkg/'plans'/row['arm'];[job]=read(folder/'suite.json')
        actor,opts,tmpl=load_manifest(folder/'manifest.json',pkg,method=job['policy'])[job['policy']]
        if 'periods' in job:
            from dataclasses import replace
            assert len(set(job['periods']))==1 and sum(job['periods'])<=opts.steps
            opts=replace(opts,steps=sum(job['periods']),rounds=len(job['periods']))
        row['steps_per_block']=opts.steps//opts.rounds
        row['synthetic_actor_cases']=test_actor(actor,opts)
        row['synthetic_proxy']=test_predictor(job,tmpl)
        print(row['arm'],row['mode'],'OK',flush=True)
stats.update(torch=str(torch.__version__),cpu_only=True,codec_test=False,backbone_loaded=False)
(N/'encoder_local.json').write_text(json.dumps(stats,indent=1)+'\n')
print('OK',stats['files'],'files',stats['distinct_weights'],'weights')
