"""Build a portable FTIC-L encoder supplement from the frozen evaluation manifest."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
CE = ROOT/'experiments/code-editing'
SOURCE = '''
    action_bank base codec_env decode_image edit_world impulse model_id pack
    policy_data policy_metrics response_codec response_infer response_policy
    search search_student seq_reinforce target_confidence template_world
'''.split()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def assemble(manifest, weights_root):
    parts = {'frozen.json':manifest.read_bytes(),
             'README.md':(CE/'docs/deploy_response.md').read_bytes()}
    entries = json.loads(parts['frozen.json'])
    if not entries or len(set(r['name'] for r in entries))!=len(entries):
        raise ValueError('A unique list of methods is required')
    for item in entries:
        for key in ('templates','weights','world_weights'):
            if not item.get(key):
                continue
            path = Path(item[key])
            if (path.is_absolute() or path.parts[0]!='overnight-1227' or
                    '..' in path.parts or path.suffix!='.pt' or len(path.parts)!=3):
                raise ValueError('Invalid weight file name')
            raw = (weights_root/path).read_bytes()
            if digest(raw)!=item[key+'_sha256']:
                raise ValueError(f'Wrong weights for {item["name"]} / {key}')
            parts[path.as_posix()] = raw
    files = [CE/'src'/f'{module}.py' for module in SOURCE]
    files += [CE/'requirements-gpu.txt', CE/'requirements-cpu.txt', CE/'ops/live_response.py']
    for directory in ('lib','lib/codec','lib/models'):
        files += sorted((CE/directory).glob('*.py'))
    for file in files:
        parts[file.relative_to(CE).as_posix()] = file.read_bytes()
    contents = ''.join(f'{digest(data)}  {key}\n' for key,data in sorted(parts.items()))
    parts['SHA256SUMS'] = contents.encode()
    return parts


def build(a):
    files = assemble(a.manifest,a.weights_root)
    with ZipFile(a.out,mode='x',compression=ZIP_DEFLATED,compresslevel=5) as bundle:
        for name,data in sorted(files.items()):
            bundle.writestr('ftic-policy/'+name,data)
    with ZipFile(a.out) as bundle:
        if len(bundle.namelist())!=len(files):
            raise ValueError('Duplicate or missing release members')
        for name,data in files.items():
            if bundle.read('ftic-policy/'+name)!=data:
                raise IOError(name)
    print(len(files),'files,',len([k for k in files if k.endswith('.pt')]),'weights')
    print(digest(a.out.read_bytes()),a.out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'results/overnight-1227/frozen.json')
    p.add_argument('--weights-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    build(p.parse_args())
