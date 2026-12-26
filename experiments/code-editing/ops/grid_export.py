"""Stream only finished trials for one hyperparameter, with no images or GT."""
import sys,tarfile,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def list_files(level,first,n):
    assert -3<=level<=3
    names=(root/'inputs/test.txt').read_text().splitlines()[first:first+n]
    assert len(names)==n
    folder=root/'runs/L7'
    for name in names:
        base=name[:-4];key=base+f'_z{level:+d}.json'
        path=folder/'packets'/key
        meta=json.loads(path.read_text())
        assert len(meta['trial'])==14 and meta['trial'][-1]['step']==2000
        assert meta['config']['tag']=='L7' and meta['config']['split']=='test'
        yield path;yield folder/key
        def checked(f,item):
            data=f.read_bytes()
            assert f.parent==folder/'packets' and not f.is_symlink()
            assert item['size']==len(data) and item['sha']==hashlib.sha256(data).hexdigest()
            return f
        yield checked(folder/'packets'/(base+'_base.bin'),meta['base'])
        for item in meta['trial']:
            assert item['zidx']==level
            f=checked(folder/'packets'/item['stream'],item)
            yield f
            yield folder/(f.stem+'.npz')
if __name__=='__main__':
    args=sys.argv[1:]
    files=list(list_files(*map(int,args[:3])))
    assert all(f.is_file() and not f.is_symlink()for f in files)
    if args[3:]==['--stream']:
        with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz')as t:
            for f in files:t.add(f,arcname=str(f.relative_to(root)),recursive=False)
    else:
        import zipfile
        for f in files:
            if f.suffix=='.npz':
                with zipfile.ZipFile(f)as z:assert z.testzip()is None and set(z.namelist())=={'q.npy','r.npy','idx.npy','dy.npy'}
        print('verified',args[:3],len(files),'files')
