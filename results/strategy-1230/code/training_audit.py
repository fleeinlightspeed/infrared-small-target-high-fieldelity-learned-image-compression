"""Check the schedule, count actual evaluations and directions over complete E1 batches."""
import json,math,hashlib,argparse,csv
from pathlib import Path
import numpy as np

def read(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def summary(batches):
    def combine(parts):
        aa=np.sum(np.array(parts,dtype='float64').reshape(-1,6),0)
        valid,n,flip,absolute,base,actual=aa
        return dict(all=int(valid),comparable=int(n),flip=int(flip),fraction=float(flip/n) if n else None,
                    mae=float(absolute/valid) if valid else None,
                    mean_cached=float(base/valid) if valid else None,
                    mean_real=float(actual/valid) if valid else None)
    res={k:combine([r[k] for r in batches]) for k in ('reward','advantage','adv_edit','adv_stop')}
    res.update(batches=len(batches),steps=sum(2 for r in batches),images=sum(len(r['images']) for r in batches),
               elapsed=sum(r['seconds'] for r in batches),measured=sum(r['unique_new'] for r in batches),
               padding=sum(r['padded'] for r in batches),edits=sum(r['active'] for r in batches),
               scalar_checks=sum(len(r['scalar_checks']) for r in batches),
               max_rel=max([s['max_relative'] for r in batches for s in r['scalar_checks']] or [0.]),
               mean_grad=float(np.mean([r['training'][1] for r in batches])))
    res['by_depth']={j:{field:combine([r['by_depth'][str(j)][field] for r in batches if str(j) in r['by_depth']])
                        for field in ('r','a')} for j in (1,2,4,8,16,24,32)}
    return res

def run(root,partial=False):
    f=root/'runs/E1/fit'
    meta=read(f/'config.json')
    base=root.parent/'serial-1229/runs/M07/fit'
    expected=base/'orders.json'
    assert digest(expected)==meta['schedule']
    orig=[(e,j,*item) for e,epoch in enumerate(read(expected)) for j,item in enumerate(epoch,1)]
    assert len(orig)==1687
    metrics=[json.loads(line) for line in (base/'metrics.jsonl').read_text().splitlines()]
    assert meta['initial_tensor']==metrics[0]['tensor_sha']
    batches=[]
    epochs={}
    for k,(e,j,images,d,t) in enumerate(orig,1):
        file=f/'batches'/f'{k:04d}.json'
        if partial and not file.is_file():break
        item=read(file)
        assert [item[a] for a in ('batch','updates','epoch','within','images','direct','steps')]==[k,2*k,e,j,images,d,t]
        assert item['active']==item['reward'][0]==item['adv_edit'][0]
        assert item['advantage'][0]==item['adv_edit'][0]+item['adv_stop'][0]
        assert item['unique_new']<=item['active']<=len(images)*32*t
        assert item['padded']==(-item['unique_new'])%16
        assert abs(item['active']-item['training'][3]*len(images)*32)<.01
        assert all(math.isfinite(x) for x in item['training'])
        if 'sha' in item and not partial:
            assert item['sha']==digest(f/f'epoch_{e:03d}.pt')
        batches.append(item)
        epochs.setdefault(e,[]).append(item)
    if not partial:
        assert len(batches)==1687 and len(epochs)==46
        assert batches[-1]['sha']==digest(f/'final.pt')!=metrics[-1]['sha']
    total=summary(batches)
    data={e:summary(part) for e,part in epochs.items()}
    total['by_epoch']=data
    k=len(batches)
    secs=total['elapsed']
    rows=[]
    for e,items in epochs.items():
        v=data[e]
        rows.append(dict(epoch=e,batches=len(items),updates=items[-1]['updates'],images=v['images'],edits=v['edits'],
                    mean_len=v['edits']/(32*v['images']),joint=v['measured'],seconds=v['elapsed'],
                    reward_flip=v['reward']['fraction'],adv_flip=v['advantage']['fraction'],
                    reward_mae=v['reward']['mae'],adv_mae=v['advantage']['mae'],mean_grad=v['mean_grad'],
                    weight_sha=items[-1].get('sha','')))
    if not partial:
        assert total['images']==26587
        (root/'real_training.json').write_text(json.dumps(total,indent=1,allow_nan=False))
        with (root/'real_epochs.csv').open('w') as out:
            w=csv.DictWriter(out,fieldnames=rows[0])
            w.writeheader();w.writerows(rows)
    print('Batches',k,'last',rows[-1])
    print(json.dumps({key:val for key,val in total.items() if not key.startswith('by_')},indent=1))
    return total
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    run(**vars(p.parse_args()))
