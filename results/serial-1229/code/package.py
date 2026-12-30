"""Export a runnable package for the zero-call reference and frozen alternative encoders."""
import json,hashlib,shutil,sys,ast,zipfile
from pathlib import Path
from report import ROOT,read
from check_legacy import hashfile
SOURCE=ROOT.parents[1]/'experiments/code-editing'
def dep_sources():
    folder=SOURCE/'src'
    wanted={'reduced_infer','dynamic_infer','dynamic_graph','response_policy','edit_world'}
    done=set()
    while wanted:
        key=wanted.pop()
        if key in done:continue
        file=folder/(key+'.py');done.add(key)
        yield file
        for node in ast.walk(ast.parse(file.read_text())):
            names=[n.name for n in node.names] if isinstance(node,ast.Import) else ([node.module] if isinstance(node,ast.ImportFrom) else [])
            for name in names:
                if name and (folder/(name+'.py')).is_file():wanted.add(name)
def save(folder,arms):
    folder.mkdir(parents=True,exist_ok=False)
    (folder/'src').mkdir()
    (folder/'assets').mkdir()
    for f in dep_sources(): shutil.copyfile(f,folder/'src'/f.name)
    for k in ['lib/models','lib/codec']:
        shutil.copytree(SOURCE/k,folder/k,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for k in ['sft','modulation']:shutil.copyfile(SOURCE/('lib/'+k+'.py'),folder/('lib/'+k+'.py'))
    shutil.copyfile(ROOT/'code/deploy.py',folder/'src/deploy.py')
    contents=(ROOT/'code/evaluate.py').read_text()
    snippet=contents[contents.index('class Step'):contents.index('def setfile')]
    header="""import torch
from torch import nn
import dynamic_graph as graph
from edit_world import begin,advance
from response_policy import Trace,valid_moves,proxy_score,current_features,static_features,plan

"""
    (folder/'src/runtime.py').write_text(header+snippet)
    files={}
    for arm in arms:
        src=ROOT/'runs'/arm
        cfg=read(src/'hold/config.json')
        doc=cfg['jobs'][0]
        spec=next(x for x in cfg['config'] if x['name']==doc['policy'])
        assert doc['mode']=='roi' and doc['observation']=='zero'
        assert spec['config']['mode'] in ['teacher','rule','dynamic']
        dst=folder/'plans'/arm
        dst.mkdir(parents=True)
        for entry,keys in [(spec,['weights','templates','world_weights']),(doc,['predictor','refiner'])]:
            for k in keys:
                if k not in entry:continue
                digest=entry['sha256' if k=='predictor' else k+'_sha256']
                rel=entry[k]
                paths=[ROOT.parent/rel,ROOT/'assets/history'/rel,
                       ROOT.parent/'reduced-followup'/rel.partition('/')[2]]
                f=next(p for p in paths if p.is_file() and hashfile(p)==digest)
                if digest not in files:
                    files[digest]=f'assets/{k}_{digest[:16]}.pt'
                    shutil.copyfile(f,folder/files[digest])
                entry[k]=files[digest]
        for n,e in [('manifest',spec),('suite',doc)]:
            (dst/(n+'.json')).write_text(json.dumps([e],indent=2)+'\n')
    shutil.copyfile(SOURCE/"requirements-gpu.txt",folder/"requirements-gpu.txt")
    if (ROOT/'ENCODER.md').exists(): shutil.copyfile(ROOT/'ENCODER.md',folder/'README.md')
    for f in sorted((folder/'src').glob('*.py')):compile(f.read_text(),str(f),'exec')
    checks=sorted(f for f in folder.rglob('*') if f.is_file())
    (folder/'SHA256SUMS').write_text(''.join(hashfile(f)+'  '+str(f.relative_to(folder))+'\n' for f in checks))
    print('assembled',len(checks),'files',len(files),'distinct weight files and',len(arms),'modes')
if __name__=='__main__':save(ROOT/sys.argv[1],sys.argv[2:])

