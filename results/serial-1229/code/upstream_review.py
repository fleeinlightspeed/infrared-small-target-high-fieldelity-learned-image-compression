"""Verify original and newly trained files and retained learning records, without CUDA or torch."""
import sys,json,hashlib
from pathlib import Path
from datetime import datetime
from report import ROOT,save_csv,read,load,aligned

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def metric(p):
    excluded={'time','seconds','peak_mib','elapsed','peak','memory_mib'}
    for line in p.read_text().splitlines():
        if line.strip():
            yield {k:v for k,v in json.loads(line).items() if k not in excluded}
def norm(p,stage):
    data=read(p)
    if stage<=2:
        opts=data['args']
        opts.pop('out')
        if stage==2:
            start=opts.pop('start')
            data['hashes']['start']=data['hashes'].pop(start)
    return data
def main(limit):
    rows=[];total=0
    checks=(ROOT/'assets/response_tables.sha256').read_text().splitlines()
    assert len(checks)==4
    assert all(checks[i].split()[0]==checks[i+1].split()[0] for i in (0,2))
    for i in range(1,limit+1):
        tag=f'J{i:02d}'
        d=ROOT/'runs'/tag; x=d/'fit'
        assert int((d/'status').read_text())==0
        record=read(d/'comparison.json')
        t0,t1=[datetime.fromisoformat((d/key).read_text().strip().replace('Z','+00:00')) for key in ('start','end')]
        y=ROOT/'assets/upstream'/record['original']
        log='metrics.jsonl' if i<=2 else 'learning.jsonl'
        cfg='config.json' if i<=2 else 'fit.json'
        actual,orig=norm(x/cfg,i),norm(y/cfg,i)
        changes={k for k in set(actual)|set(orig) if actual.get(k)!=orig.get(k)}
        assert changes==set(record['metadata_differences'])
        sources=[]
        if 'source' in changes:
            a,b=actual['source'],orig['source']
            sources=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))
        assert not (changes & {'fit','train','hold','dev','steps','seed','views','initial','weights'})
        current,past=list(metric(x/log)),list(metric(y/log))
        assert len(current)==len(past)==record['records']
        n=sum(a==b for a,b in zip(current,past))
        assert n==record['same_records']
        step=''
        if i>2:
            source=ROOT/'assets/upstream/source'
            assert sha(source/'compact.json')==actual['config']
            assert sha(source/'ops'/('fit_reduced_'+record['kind']+'.py'))==actual['code']
            step=read(x/'best.json')['step']
            assert step==record['chosen']['new'] and read(y/'best.json')['step']==record['chosen']['original']
        if i in (4,5):
            assert actual['initial']==sha(ROOT/'runs/J03/fit/proxy.pt')
        same=0;arrays=0
        for v in record['weights']:
            f=v['file']
            assert v['actual']==sha(x/f) and v['old']==sha(y/f)
            assert v['exact_file']==((x/f).read_bytes()==(y/f).read_bytes())
            if v['exact_file']: assert v['exact_contents']
            same+=int(v['exact_file']);arrays+=int(v['arrays'])
        total+=same
        row=dict(id=tag,model=record['kind'],budget=record['last'],best=step,rows=record['records'],identical=n,
                 files=len(record['weights']),matched=same,tensor_entries=arrays,
                 logged_s=round(float(record['training_seconds']),2),elapsed_s=int((t1-t0).total_seconds()),
                 config_changes=' '.join(sorted(changes)),source_changes=' '.join(sources))
        rows.append(row)
        print(tag,record['kind'],step,n,len(current),same,arrays,row['logged_s'],row['elapsed_s'],sources)
    # Inspect the evaluated weights in the actual deployment record, in addition to the old training directory.
    def fit(tag,f):return sha(ROOT/'runs'/tag/'fit'/f)
    if limit>=2:
        assert norm(ROOT/'runs/J02/fit/config.json',2)['hashes']['start']==fit('J01','world.pt')
    if limit>=3:
        for tag in ['G01','G02','G03','G04']:
            assert read(ROOT/'runs'/tag/'fit/config.json')['initial']==fit('J03','proxy.pt')
    for k,split in [('E00','hold'),('E01','test')]:
        cfg=read(ROOT/'runs'/k/split/'config.json')
        job,=cfg['jobs']
        action,=[x for x in cfg['config'] if x['name']==job['policy']=='R4']
        if limit>=2: assert action['world_weights_sha256']==fit('J02','world.pt')
        if limit>=4: assert job['sha256']==fit('J04','scaled.pt')
        if limit>=6:
            assert job['refiner_sha256']==sha(ROOT/'assets/upstream/reduced-1228tex/delta/delta.pt')
            assert job['refiner_sha256']!=fit('J06','delta.pt')
            if k=='E00':
                rollout=read(ROOT/'runs/J07/hold/config.json')
                assert cfg['config']==rollout['config'] and cfg['names']==rollout['names']
                rerun,=rollout['jobs']
                assert rerun['refiner_sha256']==fit('J06','delta.pt')
                shared=lambda record:{key:v for key,v in record.items() if key not in ('refiner','refiner_sha256','name')}
                assert shared(job)==shared(rerun)
    if limit>=5:
        for k in ['P03','P11','P13']:
            job,=read(ROOT/'runs'/k/'hold/config.json')['jobs']
            assert job['sha256']==fit('J05','proxy.pt')
    save_csv(ROOT/'upstream_review.csv',rows)
    if limit>=6:
        _,left=load('E00','hold');_,right=load('J07','hold')
        aligned(left,right)
        diff=[]
        for u,v in zip(left,right):
            out=dict(name=u['name'],same_packet=u['sha']==v['sha'],sse_change=v['sse']-u['sse'])
            for col in ['sse','decisions','planned','edits','passes','size','reason','sha']:
                out[col+'_old']=u[col];out[col+'_new']=v[col]
            diff.append(out)
        save_csv(ROOT/'delta_replay.csv',diff)
        print('same file',sum(q['same_packet'] for q in diff),'changed counts',
           {k:sum(q[k+'_new']!=q[k+'_old'] for q in diff) for k in ['decisions','planned','edits','passes','size','reason']})
    print(total,'exact files',sum(v['identical'] for v in rows),'matched records',sum(v['elapsed_s'] for v in rows),'wall s')
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 6)

