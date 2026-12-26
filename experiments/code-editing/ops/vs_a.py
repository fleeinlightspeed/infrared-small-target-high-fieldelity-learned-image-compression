"""Compare the frozen A control on the same device, preserving the L-referenced estimates."""
from analyze import *
from packets import parts
from extra import read
import argparse

def check(tag):
    p=run/tag
    cfg=json.loads((p/'manifest.json').read_text())
    assert cfg['arch']=='A' and cfg['split']=='test'
    files=cfg['images']
    names=[r['name']for r in files]
    assert names==(root/'inputs/test.txt').read_text().splitlines()[:len(names)]
    rows=load(tag)['base']
    assert set(names)==set(rows)
    objs={n:[]for n in names}
    for r in read(p/'objects.csv'):objs[r['name']].append((int(r['area']),float(r['mse'])))
    dists={}
    for r in read(p/'dists.csv'):
        n=r['name']
        assert r['sha']==rows[n]['sha'] and n not in dists
        dists[n]=float(r['dists'])
    assert set(names)==set(dists)
    for f in files:
        n=f['name'];r=rows[n]
        assert f['size']==r['bytes'] and r['sha']==f['sha']
        assert parts(p/'packets'/f['stream'],dict(f,dy=1.,zidx=0))['magic']=='FLX1'
        assert len(objs[n])==r['object_count'] and sum(a for a,_ in objs[n])==r['target_px']
        assert abs(sum(a*b for a,b in objs[n])-r['target_sse'])<1e-5
    print('control A',cfg['device'],cfg['deterministic'],len(names),'verified')
    return cfg,names,rows,dists

def compare(tag,table):
    cfg,names,rows,dists=check(tag)
    if not table:return
    d=root/'tables'/table
    info=json.loads((d/'stats.json').read_text())
    audit=json.loads((d/'audit.json').read_text())
    ordered=info['names']
    n=len(ordered)
    assert names[:n]==ordered and info['rows'][0]['label']=='L'
    assert cfg['device']=='cuda' and cfg['deterministic']
    idx=np.random.default_rng(20261226).integers(0,n,size=(5000,n))
    base=[rows[a]for a in ordered];pred=np.array([dists[a] for a in ordered])
    def record(label,data,dist):
        metric=summarize(data,base,idx,label)
        m=v(data,'instance_mse_sum');m0=v(base,'instance_mse_sum')
        interval=ci(10*np.log10(m0[idx].sum(1)/m[idx].sum(1))) if n>1 else [None]*2
        return dict(**metric,dists=float(np.mean(dist)),dists_delta=float((dist-pred).mean()),
                    inst_gain=float(10*np.log10(m0.sum()/m.sum())),inst_lo=interval[0],inst_hi=interval[1])
    totals=[record('A',base,pred)]
    for s,t in zip(info['rows'],audit['rows']):
        label=s['label']
        if label=='L':key=info['rows'][1]['label'].rsplit('_',1)[0];kind='base'
        else:key,kind=label.rsplit('_',1)
        mapping=load(key)[kind]
        data=[mapping[x]for x in ordered]
        assert all(a['arch']=='L' for a in data)
        records={r['name']:r for r in read(run/key/'dists.csv') if r['kind']==kind}
        assert all(records[x]['sha']==mapping[x]['sha'] for x in ordered)
        result=record(label,data,np.array([float(records[x]['dists'])for x in ordered]))
        assert result['bytes']==s['bytes'] and abs(result['target']-s['target'])<1e-8
        assert abs(result['dists']-t['dists'])<1e-8
        totals.append(result)
    output(d/'versus_A.csv',totals)
    (d/'versus_A.json').write_text(json.dumps(totals,allow_nan=False,indent=1))
    print(table,n,len(totals),'methods compared versus A')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='originalA')
    p.add_argument('--table',default='')
    compare(**vars(p.parse_args()))
