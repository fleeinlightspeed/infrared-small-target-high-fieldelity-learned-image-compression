"""Assemble a self-contained source and trained-policy supplement. No deployment keys."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from package_response import CE, SOURCE, digest

MODULES = list(dict.fromkeys([*SOURCE,*'''dynamic_cache dynamic_codec dynamic_extend dynamic_feedback
    dynamic_geometry dynamic_graph dynamic_infer dynamic_policy dynamic_rounds
    dynamic_spatial dynamic_sensitivity'''.split()]))
TOP = 'ftic-dynamic'


def release_doc(name):
    # Markdown targets differ between the repository and the flat deployment ZIP.
    contents = (CE/'docs'/name).read_bytes()
    return contents.replace(b'](dynamic_policy.md)',b'](method.md)').replace(
        b'](deploy_dynamic.md)',b'](README.md)')


def parts(manifest,root,names):
    original = json.loads(manifest.read_text())
    table = {entry['name']:entry for entry in original}
    if len(table)!=len(original) or len(names)!=len(set(names)) or not names:
        raise ValueError('Expected unique names')
    methods = [table[k] for k in names]
    if any(r['config'].get('mode','dynamic')!='dynamic' for r in methods):
        raise ValueError('The inference release only includes the new actor')
    files = {'README.md':release_doc('deploy_dynamic.md'),
             'method.md':(CE/'docs/dynamic_policy.md').read_bytes(),
             'frozen.json':json.dumps(methods,indent=1).encode(),
             'parent.sha256':(digest(manifest.read_bytes())+'  evaluation/frozen.json\n').encode(),
             'evaluation/frozen.json':manifest.read_bytes()}
    for entry in methods:
        for k in ('weights','templates','world_weights'):
            r = Path(entry[k])
            if r.is_absolute() or '..' in r.parts or r.suffix!='.pt' or r.parts[0] not in (
                    'dynamic-1227','overnight-1227'):
                raise ValueError('Expected a relative file in one of the known weight trees')
            data = (root/r).read_bytes()
            if digest(data)!=entry[k+'_sha256']:
                raise ValueError(f'Unexpected checksum for {r}')
            files[r.as_posix()] = data
    targets = [CE/'src'/f'{k}.py' for k in MODULES if k not in ('decode_image','response_infer')]
    targets += [CE/'requirements-gpu.txt',CE/'requirements-cpu.txt',CE/'ops/live_response.py']
    for folder in ('lib','lib/codec','lib/models'):
        targets.extend(sorted((CE/folder).glob('*.py')))
    for path in targets:
        files[path.relative_to(CE).as_posix()] = path.read_bytes()
    files['SHA256SUMS'] = ''.join(f'{digest(data)}  {key}\n' for key,data in sorted(files.items())).encode()
    return files


def archive(files,output,top=TOP):
    with ZipFile(output,'x',compression=ZIP_DEFLATED,compresslevel=5) as bundle:
        for key,data in sorted(files.items()):
            if '..' in Path(key).parts or key.startswith('/'):
                raise ValueError(key)
            info = ZipInfo(f'{top}/{key}',date_time=(2026,12,27,0,0,0))
            info.external_attr = 0o100644 << 16
            info.compress_type = ZIP_DEFLATED
            bundle.writestr(info,data)
    with ZipFile(output) as bundle:
        if len(bundle.infolist())!=len(files):
            raise IOError('Duplicated archive members')
        for k,data in files.items():
            if bundle.read(f'{top}/{k}')!=data:
                raise IOError(k)
    print(output,digest(output.read_bytes()),len(files),'entries',output.stat().st_size,'bytes')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--weights-root',type=Path,required=True)
    parser.add_argument('--methods',nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--transforms',action='store_true',help='Include the optional CUDA transform API')
    args = parser.parse_args()
    files = parts(args.manifest,args.weights_root,args.methods)
    if args.transforms:
        del files['SHA256SUMS']
        files['src/dynamic_backbone.py'] = (CE/'src/dynamic_backbone.py').read_bytes()
        files['ACCELERATION.md'] = release_doc('accelerate_dynamic.md')
        files['SHA256SUMS'] = ''.join(f'{digest(data)}  {key}\n' for key,data in sorted(files.items())).encode()
    archive(files,args.out,TOP+'-fast' if args.transforms else TOP)
