"""CPU-only split inventory, content matches and near-duplicate screening. No model."""
from pathlib import Path
from PIL import Image
import io,json,zipfile,hashlib,collections
import numpy as np

ROOT=Path('strategy-1230')
R=Path('/FLIC/ICLR2024-FTIC')
S1=R/'stage1_flic_per_dataset_20261207'
S2={'ir':R/'stage2_flic_per_dataset_20261207', 'si':R/'stage2_flic6_per_dataset_20261207'}
DATA={'ir':'IRSTD-1K','si':'SIRST'}
EVAL={'ir':Path('inputs/native'),'si':Path('dynamic-1227/crossprep/SIRST')}
def path_pair(dataset,filename,split='train'):
    return (S1/'inputs'/DATA[dataset]/split/filename,S2[dataset]/'masks'/DATA[dataset]/split/filename)
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text())
def descriptor(raw):
    with Image.open(io.BytesIO(raw)) as im:
        rgb=im.convert('RGB')
        x=np.array(rgb.convert('L').resize((32,32),Image.Resampling.BOX),dtype=np.float64)
        x=x.flatten()
        x-=x.mean()
        return sha(rgb.tobytes()),x/max(1.e-12,np.linalg.norm(x)),rgb.size
def inventory():
    source=S1/'splits.json'
    info=read(source)
    assert info['seed']==42
    s=read(Path('large/split.json'))
    fit=read(Path('serial-1229/clean_cache/config.json'))['fit']
    assert s['train'][:583]==fit
    names={'n_train':fit,'n_val':s['val'],'n_hold':s['train'][583:],
           'n_test':Path('inputs/test.txt').read_text().splitlines()}
    items={}
    def add(group,name,raw,gt=None):
        key=group+'/'+name
        assert key not in items
        px,x,shape=descriptor(raw)
        assert shape==((256,256) if group.startswith('n_') else (512,512))
        row=dict(name=name,group=group,pixels=px,raw=sha(raw),desc=x)
        if gt is not None:
            with Image.open(io.BytesIO(gt)) as m:
                assert m.size==shape
                a=np.asarray(m.convert('L'))
                row.update(ground=sha(gt),gt_pixels=int((a>0).sum()),mask_values=np.unique(a).tolist())
        items[key]=row
    for group,files in names.items():
        src=Path('inputs/raw.zip' if group=='n_test' else 'inputs/correction/train.zip')
        with zipfile.ZipFile(src) as z:
            for n in files:add(group,n,z.read(n))
        print(group,len(files),flush=True)
    for d in ('ir','si'):
        path=EVAL[d]
        with zipfile.ZipFile(path/'raw.zip') as z:
            if d=='ir':
                tests=(path/'test.txt').read_text().splitlines()
                assert len(tests)==201
                for n in tests:add('ir_test',n,z.read(n))
            else:
                tests=(path/'val.txt').read_text().splitlines()
                assert len(tests)==34 and sorted(tests)==sorted(info['datasets']['SIRST']['val'])
                for n in tests:assert z.read(n)==path_pair('si',n,'val')[0].read_bytes()
        split=info['datasets'][DATA[d]]
        assert not set(split['train']) & set(split['val'])
        for part in ('val','train'):
            files=sorted(split[part])
            assert len(set(files))==len(files)
            for n in files:
                image,mask=path_pair(d,n,part)
                add(d+'_'+part,n,image.read_bytes(),mask.read_bytes())
            print(d,part,len(files),flush=True)
    keys=list(items)
    vectors=np.stack([items[k].pop('desc') for k in keys])
    hashes=[items[k]['pixels'] for k in keys]
    groups=[items[k]['group'] for k in keys]
    ref=[j for j,g in enumerate(groups) if not g.endswith('_train')]
    train=[j for j,g in enumerate(groups) if g=='n_train']
    other=[j for j,g in enumerate(groups) if g in ('ir_train','si_train')]
    # For the existing split report diagnostics without changing the frozen NUDT baseline.
    images=set(hashes[j] for j in ref)
    original_collisions=[keys[j] for j in train if hashes[j] in images]
    all_corr=vectors[other]@vectors.T
    review=[]
    blocked=set()
    seen=set(hashes[j] for j in ref+train)
    for i,j in enumerate(other):
        values=all_corr[i,ref+train]
        nearest=(ref+train)[int(values.argmax())]
        overlap=hashes[j] in seen
        if overlap or values.max()>=.999:
            reason='identical pixels' if overlap else 'close thumbnail'
            review.append(dict(name=keys[j],closest=keys[nearest],correlation=float(values.max()),reason=reason))
            blocked.add(keys[j])
        seen.add(hashes[j])
    included=[keys[j] for j in other if keys[j] not in blocked]
    assert len(set(items[k]['pixels'] for k in included))==len(included)
    assert set(items[k]['pixels'] for k in included).isdisjoint(images)
    summary=dict(source_sha=sha(source.read_bytes()),count=dict(collections.Counter(groups)),
                 train_count=dict(collections.Counter(k.split('/')[0] for k in included)),
                 NUDT_collisions=original_collisions,exclusions=review,
                 excluded_count=len(review),n_train=583+len(included),
                 empty_gt=sum(items[k]['gt_pixels']==0 for k in included),
                 nonbinary_masks=sum(len(items[k]['mask_values'])>2 for k in included))
    print(json.dumps({**summary,'exclusions':review[:3]},indent=1),flush=True)
    (ROOT/'splits.json').write_text(json.dumps(dict(summary=summary,added=included,files=items),
                                              indent=1,allow_nan=False))
if __name__=='__main__':inventory()
