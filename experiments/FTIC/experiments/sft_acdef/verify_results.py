from pathlib import Path
import csv,math,hashlib,zipfile,json
import numpy as np
base=Path(__file__).resolve().parent
def read(name):
    with (base/name).open() as f:
        return list(csv.DictReader(f))
def write(name,rows):
    with (base/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

coverage=read('coverage.csv')
missing=np.array([int(r['hits05'])<int(r['n']) for r in coverage])
assert len(missing)==664 and sum(missing)==17
assert sum(int(r['target']) for r in coverage)==28315
entries=[]
all_images=[]
all_objects=[]
history=read('history.csv')
report=read('summary.csv')
assert len(history)==500 and len(report)==5
assert (base/'after_training.log').read_text().count('.pt: OK')==50
assert 'EVALUATION_COMPLETE' in (base/'after_training.log').read_text()
for g in 'ACDEF':
    res,=[r for r in report if r['group']==g]
    assert [int(r['epoch']) for r in history if r['group']==g]==list(range(1,101))
    ims=read(f'{g}/eval_100/images.csv')
    objs=read(f'{g}/eval_100/objects.csv')
    assert [r['name'] for r in ims]==[r['name'] for r in coverage]
    assert all(int(r['bytes'])==sum(int(r[k]) for k in ['header','y','z']) for r in ims)
    assert len(objs)==945
    all_images.extend(ims)
    all_objects.extend(objs)
    def vec(key):
        return np.array([float(r[key]) for r in ims])
    def db(value):
        return 10*math.log10(255**2/value)
    area=vec('target_px')
    error=vec('target_sse')
    assert np.isclose(vec('bytes').sum()*8/(len(ims)*65536),float(res['bpp']))
    assert np.isclose(db(error.sum()/area.sum()),float(res['target_psnr']))
    assert np.isclose(db(np.mean([float(o['mse']) for o in objs])),float(res['instance_psnr']))
    if g=='A': reference=error
    for k,select in [('miss',missing),('covered',~missing)]:
        entries.append(dict(group=g,subset=k,images=int(select.sum()),pixels=int(area[select].sum()),
            target_psnr=db(error[select].sum()/area[select].sum()),delta_A=10*math.log10(reference[select].sum()/error[select].sum())))
write('coverage_groups.csv',entries)
write('all_images.csv',all_images)
write('all_objects.csv',all_objects)
print('verified',len(history),len(all_images),len(all_objects))
files='README.md train.py modulation.py evaluate.py preflight.py import_maps.py pred.z pred04.z summarize.py interim.py figures.py verify_results.py history.csv summary.csv sizes.csv paired.csv all_images.csv all_objects.csv AC100_oracle.csv AC100_thresholds.csv oracle_paired.csv coverage.csv coverage_groups.csv after_training.log training.png test.png'.split()
files.extend(str(p.relative_to(base)) for p in sorted(base.glob('[ACDEF]/eval_100*/*.csv')))
target=base/'SFT-ACDEF.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
    for p in files: z.write(base/p,p)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    print(target.name,len(z.namelist()),target.stat().st_size)
