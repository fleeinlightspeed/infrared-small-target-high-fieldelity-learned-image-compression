"""Build a reproducible encoder bundle, without data or the private FTIC-L model."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path,PurePosixPath
import tarfile
import zipfile

from audit_block_grpo import digest,load


def manifest(files):
    return ''.join(sha256(body).hexdigest()+'  '+key+'\n'
                   for key,body in sorted(files.items())).encode()


def safe_name(key):
    p=PurePosixPath(key)
    if p.is_absolute() or '..' in p.parts or str(p)!=key:
        raise ValueError(key)
    if p.suffix in ('.flx','.pem','.env','.key','.bin','.pyc','.zip') or p.name in ('id_rsa','resume.pt'):
        raise ValueError(key)
    return p


def bundle(code,data,suite,out):
    files={}
    for p in [*code.glob('src/**/*.py'),*code.glob('lib/**/*.py'),code/'ops/check_block_entry.py',
              code/'requirements-cpu.txt',code/'requirements-gpu.txt']:
        assert p.is_file() and not p.is_symlink()
        files[p.relative_to(code).as_posix()]=p.read_bytes()
    files['README.md']=(code/'docs/block_grpo.md').read_bytes()
    template=code/'compact.json'
    if not template.is_file():
        template=data.parent/'dynamic-1227/compact.json'
    files['compact.json']=template.read_bytes()
    base=next(r for r in load(template) if r['name']=='R4')
    files['jobs.json']=(suite/'jobs.json').read_bytes()
    jobs=load(suite/'jobs.json')
    if (suite/'selection.json').exists():
        selection=load(suite/'selection.json')
        assert selection['template']==load(template)
        assert selection['manifest_sha256']==digest(suite/'jobs.json')
        assert [j['name'] for j in jobs]==selection['run_names']
        for f in ('selection.csv','selection.json'):
            files[f]=(suite/f).read_bytes()
    else:
        assert [j['name'] for j in jobs]==['A0','B0']
    # Initial estimator and frozen joint model may be stored alongside previous
    # results, or inside an already extracted source archive.
    archive=code/'weights/estimators.json'
    previous=load(archive) if archive.is_file() else {}
    index={}
    for job in jobs:
        label=job['name']
        assert label.isalnum() and job['policy']=='R4' and job['mode']=='roi'
        for key in ('actor','predictor','refiner'):
            if key not in job:
                continue
            name=job[key]
            h=job['sha256' if key=='predictor' else key+'_sha256']
            if h==base['weights_sha256']:
                assert key=='actor' and name==base['weights']
                continue
            if h in index:
                continue
            p=safe_name(name)
            assert p.suffix=='.pt'
            if h in previous:
                src=archive.parent/safe_name(previous[h])
            elif p.parts[0]=='r4-block-grpo-1228':
                src=data/Path(*p.parts[1:])
                assert p.parts[1]==label and p.name.startswith(('actor-','delta-'))
            else:
                assert name in ('reduced-1228tex/gain/scaled.pt','reduced-1228tex/delta/delta.pt')
                src=data.parent/'reduced-followup'/Path(*p.parts[1:])
            assert not src.is_symlink() and digest(src)==h
            index[h]=label+'-'+key+'.pt'
            files['weights/'+index[h]]=src.read_bytes()
    files['weights/estimators.json']=json.dumps(index,indent=2,sort_keys=True).encode()
    files['SHA256SUMS']=manifest(files)
    with out.open('wb') as f,gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as z:
        with tarfile.open(fileobj=z,mode='w') as tar:
            for name,data in sorted(files.items()):
                entry=tarfile.TarInfo('code/'+str(safe_name(name)))
                entry.size=len(data)
                entry.mode=0o644
                tar.addfile(entry,BytesIO(data))
    print('Encoder',len(files),'files',len(index),'models',digest(out))
    return files


def research(repo,source,out):
    code=repo/'experiments/code-editing'
    data=repo/'results/r4-block-grpo'
    files={}
    def add(key,body):
        safe_name(key)
        if key in files:
            assert body==files[key]
        files[key]=body
    with tarfile.open(source,mode='r:gz') as tar:
        for item in tar:
            assert item.name.startswith('code/') and item.isfile()
            add('experiments/code-editing/'+item.name[5:],tar.extractfile(item).read())
    for path in [*code.glob('ops/*block*.py'),code/'ops/roi664_reduced.json',
                 code/'docs/block_grpo.md']:
        assert path.is_file() and not path.is_symlink()
        add(path.relative_to(repo).as_posix(),path.read_bytes())
    for path in data.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        if path.is_symlink() or path.suffix not in ('.json','.jsonl','.csv','.pt','.txt',
                                                    '.md','.png','.svg','.log','.exit'):
            raise ValueError(path)
        if path.suffix=='.pt' and not path.name.startswith(('actor-','delta-')):
            raise ValueError(path)
        add(path.relative_to(repo).as_posix(),path.read_bytes())
    add('README.md',(data/'ARCHIVE.md').read_bytes().replace(b'](../../',b'](').replace(
                          b'](./',b'](results/r4-block-grpo/'))
    files['SHA256SUMS']=manifest(files)
    with zipfile.ZipFile(out,'w') as z:
        for name,body in sorted(files.items()):
            entry=zipfile.ZipInfo(name,(2026,12,28,0,0,0))
            entry.external_attr=0o100644<<16
            z.writestr(entry,body,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
    with zipfile.ZipFile(out) as z:
        assert not z.testzip()
        for name,body in files.items():
            assert z.read(name)==body
    print('Research archive',len(files),'files',digest(out))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    code=Path(__file__).resolve().parents[1]
    data=code.parents[1]/'results/r4-block-grpo'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('encoder',type=Path)
    p.add_argument('--archive',type=Path)
    p.add_argument('--suite',type=Path,default=data/'chooseAB')
    a=p.parse_args()
    bundle(code,data,a.suite,a.encoder)
    if a.archive:
        research(code.parents[1],a.encoder,a.archive)
