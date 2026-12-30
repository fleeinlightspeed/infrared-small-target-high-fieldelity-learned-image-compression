"""Make a deterministic source release; never include dataset folders or private FTIC weights."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile


def build(code,config,proxy,out,followup=None):
    files = {}
    sources = [*code.glob('src/**/*.py'),*code.glob('lib/**/*.py'),
               *code.glob('ops/*reduced*.py'),*code.glob('ops/*reduced*.json'),
               *code.glob('ops/*reduced*.sh'),code/'requirements-gpu.txt',code/'requirements-cpu.txt']
    for t in ('dynamic_rounds','dynamic_codec','response_codec','seq_steps'):
        sources.append(code/'ops'/f'test_{t}.py')
    for path in sources:
        files[path.relative_to(code).as_posix()] = path.read_bytes()
    files['README.md'] = (code/'docs/reduced_dynamic.md').read_bytes()
    files['compact.json'] = config.read_bytes()
    files['weights/proxy.pt'] = proxy.read_bytes()
    if followup is not None:
        files['FOLLOWUP.md'] = (code/'docs/reduced_followup.md').read_bytes()
        files['README.md'] = files['README.md'].replace(b'](reduced_followup.md)',b'](FOLLOWUP.md)')
        files['FOLLOWUP.md'] = files['FOLLOWUP.md'].replace(b'](reduced_dynamic.md)',b'](README.md)')
        for kind,source in [('latent','latent/proxy.pt'),('texture','tex/proxy.pt'),
                            ('delta','delta/delta.pt')]:
            files[f'weights/{kind}.pt'] = (followup/source).read_bytes()
        if (followup/'gain/proxy.pt').exists():
            files['weights/gain.pt'] = (followup/'gain/proxy.pt').read_bytes()
            files['weights/scaled.pt'] = (followup/'gain/scaled.pt').read_bytes()
        if (followup/'split/proxy.pt').exists():
            files['weights/split.pt'] = (followup/'split/proxy.pt').read_bytes()
        if (followup/'match/proxy.pt').exists():
            files['weights/matched.pt'] = (followup/'match/proxy.pt').read_bytes()
        index = {sha256(data).hexdigest():Path(k).name for k,data in files.items() if k.endswith('.pt')}
        files['weights/estimators.json'] = json.dumps(index,indent=2,sort_keys=True).encode()
        for key in ('follow664','dhold','zhold','texhold','routeval','area','gain_dev','gain664',
                    'split_dev','split664','margin_dev','margin664','roi_dev','roi664','match_dev','match664','sparse664','stable664'):
            if key.startswith(('gain','split','margin','roi','match')) and f'ops/{key}_reduced.json' not in files:
                continue
            for job in json.loads(files[f'ops/{key}_reduced.json']):
                for digest in ('sha256','refiner_sha256'):
                    if digest in job and job[digest] not in index:
                        raise ValueError(f'No matching {digest} for {job["name"]}')
    for job in json.loads(files['ops/test_reduced.json']):
        if 'predictor' in job and job['sha256']!=sha256(files['weights/proxy.pt']).hexdigest():
            raise ValueError('Proxy digest differs from frozen experiment')
    files['SHA256SUMS'] = ''.join(sha256(data).hexdigest()+'  '+key+'\n'
                                  for key,data in sorted(files.items())).encode()
    with out.open('wb') as target,gzip.GzipFile(fileobj=target,filename='',mode='wb',mtime=0) as archive:
        with tarfile.open(fileobj=archive,mode='w') as tar:
            for key,data in sorted(files.items()):
                header = tarfile.TarInfo('code/'+key)
                header.size=len(data)
                header.mode=0o755 if key.endswith('.sh') else 0o644
                tar.addfile(header,BytesIO(data))
    print(len(files),sha256(out.read_bytes()).hexdigest(),out)


if __name__=='__main__':
    root = Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,default=root/'../../results/dynamic-1227/compact.json')
    p.add_argument('--proxy',type=Path,default=root/'../../results/reduced-1228/proxy/proxy.pt')
    p.add_argument('--followup',type=Path,default=root/'../../results/reduced-followup')
    a=p.parse_args()
    build(root,a.config,a.proxy,a.out,a.followup)
