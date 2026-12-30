"""Offline verification of one complete, independently launched encode."""
from pathlib import Path
import argparse, json, csv, hashlib
import numpy as np
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
def read(p):
    return json.loads(Path(p).read_text())
def load(arm,split):
    folder=ROOT/'runs'/arm/split
    rows=read(folder/'rows.json')
    group={k:[r for r in rows if r['method']==k] for k in ('L',arm)}
    n={'hold':64,'test':664,'val':16,'mini':32}.get(split,len(group['L']))
    assert len(rows)==n*2 and len(group[arm])==len(group['L'])==n
    assert len({r['name'] for r in group['L']})==n
    return group['L'],group[arm]
def vector(rows,field='sse'):
    return np.array([r[field] for r in rows],dtype=np.float64)
def aligned(x,y,identical=False):
    fields=['name','target','predicted']
    if identical:
        fields+=['sha','luma_sha','sse','size','edits','bg']
    assert len(x)==len(y)
    for i,(r,t) in enumerate(zip(x,y)):
        for k in fields:
            assert r[k]==t[k], (i,k,r[k],t[k])
def verify(arm,split,base,rows):
    d=ROOT/'runs'/arm/split
    sm=read(d/'summary.json')
    aligned(base,rows)
    assert (d.parent/'status').read_text().strip()=='0'
    assert read(d/'config.json')['names']==[r['name'] for r in base]
    for group in [base,rows]:
        for i,r in enumerate(group):
            f=d/'frames'/('%04d_%s.flx'%(i,r['method']))
            packed=f.read_bytes()
            assert packed.startswith(b'FLX1') and len(packed)==r['size']<=base[i]['size']
            assert hashlib.sha256(packed).hexdigest()==r['sha'], (i,'file')
            assert abs(sum(j['sse'] for j in r['objects'])-r['sse'])<1e-6
            assert sum(j['area'] for j in r['objects'])==r['target']
            assert np.isfinite([r['sse'],r['size'],r['bg']]).all()
        x=sm[group[0]['method']]
        assert x['bytes']==sum(r['size'] for r in group)
        assert abs(x['target']-10*np.log10(255**2*sum(vector(group,'target'))/sum(vector(group))))<1e-8
    assert abs(sm[arm]['gain']-10*np.log10(sum(vector(base))/sum(vector(rows))))<1e-8
    assert sm[arm]['oversize']==0
    if arm=='E00':
        # A1/hold-00 only contains actor output, without L.
        old=read(ROOT.parent/'r4-block-grpo/A1/hold-00.json')
        aligned(rows,old,True)
    elif arm=='E01':
        old=read(ROOT.parent/'reduced-followup/stable664/rows.json')
        aligned(base,[r for r in old if r['method']=='L'],True)
        aligned(rows,[r for r in old if r['method']=='R4_stable_zero'],True)
    return sm
def ratio(x,y):
    return 10*np.log10(x/y)
def compare(x,y):
    """y minus x, pooled by pixels, paired resampling unit = image."""
    aligned(x,y)
    a,b=vector(x),vector(y)
    rng=np.random.default_rng(1229)
    res=[]
    for _ in range(20):
        ids=rng.integers(0,len(a),size=(500,len(a)))
        top,bot=a[ids].sum(1),b[ids].sum(1)
        nz=(top>0)&(bot>0)
        res.extend(ratio(top[nz],bot[nz]))
    lo,hi=np.quantile(res,[.025,.975])
    leave=ratio(a.sum()-a,b.sum()-b)
    valid=(a*b)>0
    d=ratio(a[valid],b[valid])
    return dict(delta=float(ratio(a.sum(),b.sum())),lo=float(lo),hi=float(hi),
                loo_min=float(min(leave)),loo_max=float(max(leave)),
                win=int(sum(a>b)),tie=int(sum(a==b)),loss=int(sum(a<b)),
                avg=float(np.mean(d)),median=float(np.median(d)),
                identical=sum(u['sha']==v['sha'] for u,v in zip(x,y)))
def save_csv(p,table):
    if not table: return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
def run(arm,split,parent=None,verbose=True):
    base,rows=load(arm,split)
    sm=verify(arm,split,base,rows)
    s=sm[arm]
    anchor={'hold':'E00','test':'E01'}.get(split)
    groups={'L':base}
    for k in (anchor,parent):
        if k and k not in groups and k!=arm:
            l,t=load(k,split)
            aligned(base,l,True)
            groups[k]=t
    contrasts={k:compare(v,rows) for k,v in groups.items()}
    entry=dict(arm=arm,split=split,parent=parent or 'L',n=len(rows),
               psnr=s['target'],gain=s['gain'],bg=s['bg_change'],full=s['full']-sm['L']['full'],
               instance=s['instance']-sm['L']['instance'],small=s['small']-sm['L']['small'],
               bytes=s['bytes'],L_bytes=sm['L']['bytes'],oversize=s['oversize'],worse=s['worse'],
               byte_returns=s['fallback_bytes'],L_equal=contrasts['L']['identical'],
               ms=s['mean_ms'],L_ms=sm['L']['mean_ms'],ms50=float(np.median(vector(rows,'seconds'))*1e3),
               ms90=float(np.quantile(vector(rows,'seconds'),.9)*1e3),edits=s['edits'],
               synth=s['reconstructions'],max_synth=s['max_reconstructions'],
               blocks=float(np.mean([r.get('passes',0) for r in rows])),
               choices=float(np.mean([r.get('decisions',r.get('batch_sizes',[]).count(24)) for r in rows])),
               calls=float(np.mean([r.get('joint_calls',0) for r in rows])),
               start=(ROOT/'runs'/arm/'start').read_text().strip(),end=(ROOT/'runs'/arm/'end').read_text().strip())
    outcome=dict(metrics=entry,contrasts=contrasts,reasons=dict(Counter(r.get('reason','') for r in rows)))
    p=ROOT/'runs'/arm/split/'verified.json'
    p.write_text(json.dumps(outcome,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    if verbose:
        print('%s %s dB %+.5f bg %+.4f B %d/%d ms %.2f steps %.2f edits %.2f recon %.2f worse %d reasons'%(arm,split,s['gain'],s['bg_change'],s['bytes'],sm['L']['bytes'],s['mean_ms'],entry['choices'],entry['edits'],entry['synth'],s['worse']),outcome['reasons'])
        for k,t in contrasts.items():
            print(k,'{delta:+.4f} [{lo:+.4f}, {hi:+.4f}] LOO [{loo_min:+.4f}, {loo_max:+.4f}] {win}/{tie}/{loss} equal files {identical} avg {avg:+.3f}'.format(**t))
    return outcome
def collect():
    tables=[];pairs=[]
    for p in sorted((ROOT/'runs').glob('*/*/verified.json')):
        item=read(p); m=item['metrics']
        tables.append(m)
        pairs.extend(dict(arm=m['arm'],split=m['split'],reference=k,**v) for k,v in item['contrasts'].items())
    tables.sort(key=lambda e:e['start'])
    save_csv(ROOT/'metrics.csv',tables)
    save_csv(ROOT/'pairs.csv',pairs)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('parent',nargs='?')
    ap.add_argument('--split',default='hold')
    a=ap.parse_args()
    if a.arm=='ALL':
        for p in sorted((ROOT/'runs').glob('*/*/verified.json')):
            m=read(p)['metrics']
            run(m['arm'],m['split'],m['parent'],False)
    else:
        run(a.arm,a.split,a.parent)
    collect()

