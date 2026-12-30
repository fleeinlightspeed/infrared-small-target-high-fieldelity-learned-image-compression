"""Assemble the two public-to-the-workspace experiment reports and frozen source tree."""
import argparse
from hashlib import sha256
from pathlib import Path, PurePosixPath
import tarfile
import zipfile


def make_archive(repo,bundle,output):
    files = {}
    def add(key,body):
        p = PurePosixPath(key)
        if p.is_absolute() or '..' in p.parts or key in files:
            raise ValueError(key)
        if p.suffix in ('.flx','.key','.pem','.zip','.sock','.pyc') or p.name in ('.env','id_rsa'):
            raise ValueError(key)
        files[key] = body

    report = repo/'results/reduced-followup'
    for r in (repo/'results/reduced-1228',report):
        for f in sorted(r.rglob('*')):
            if not f.is_file() or '__pycache__' in f.parts:
                continue
            if f.is_symlink() or f.suffix not in ('.json','.jsonl','.md','.txt','.py','.pt','.csv','.svg','.png'):
                raise ValueError(f)
            add(f.relative_to(repo).as_posix(),f.read_bytes())
    code = repo/'experiments/code-editing'
    with tarfile.open(bundle) as archive:
        for t in archive:
            if not t.isfile() or not t.name.startswith('code/'):
                raise ValueError(t.name)
            add('experiments/code-editing/'+t.name[5:],archive.extractfile(t).read())
    for file in ('reduced_dynamic.md','reduced_followup.md'):
        add('experiments/code-editing/docs/'+file,(code/'docs'/file).read_bytes())
    add('README.md',(report/'INDEX.md').read_bytes().replace(b'](../../',b']('))
    add('SHA256SUMS',''.join(sha256(data).hexdigest()+'  '+name+'\n'
                             for name,data in sorted(files.items())).encode())
    with zipfile.ZipFile(output,'w') as archive:
        for name,body in sorted(files.items()):
            entry = zipfile.ZipInfo(name,(2026,12,28,0,0,0))
            entry.external_attr = (0o100755 if name.endswith('.sh') else 0o100644)<<16
            archive.writestr(entry,body,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    with zipfile.ZipFile(output) as archive:
        assert not archive.testzip()
        for line in archive.read('SHA256SUMS').decode().splitlines():
            h,path = line.split('  ',1)
            assert sha256(archive.read(path)).hexdigest()==h
    print(output,len(files),sha256(output.read_bytes()).hexdigest())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    a = p.parse_args()
    make_archive(a.repo,a.bundle,a.output)
