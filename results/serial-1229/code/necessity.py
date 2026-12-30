"""Check fixed training and inference controls, then pair 8 predeclared 64-image changes."""
from report import ROOT,read,compare,load,aligned,vector,ratio,save_csv
from check_legacy import hashfile
import json,sys,hashlib
import numpy as np
db=ROOT/'runs'
parents=['M07','M07','G05','X06','X07','M07','X09','X10']
def fits(k):return db/k/'fit'
def rows(p):return [json.loads(v) for v in p.read_text().splitlines() if v.strip()]
def cfg(k):return read(fits(k)/'config.json')
def working(k):
    manifest=read(db/k/'hold/config.json')
    job,=manifest['jobs']; assert job.pop('name')==k
    actor,=[r for r in manifest['config'] if r['name']==job['policy']=='R4']
    assert job['observation']=='zero' and job['stable_ties'] and actor['config']['spatial']
    return actor,job
def verified(k):return read(db/k/'hold/verified.json')
def acting(k):
    m=cfg('M07');p=cfg(k)
    assert p['args']['freeze']=={'X04':'action','X05':'stop'}[k]
    for key in m.keys()-{'args','source','trainable','gpu','torch'}:
        assert p[key]==m[key],key
    assert all(m['args'][key]==p['args'][key] for key in m['args'])
    assert m['trainable']>p['trainable']
    assert read(fits(k)/'orders.json')==read(fits('M07')/'orders.json')
    old,new=[rows(fits(key)/'metrics.jsonl') for key in ('M07',k)]
    assert len(old)==len(new)==47 and new[-1]['updates']==3374
    assert old[0]['tensor_sha']==new[0]['tensor_sha']
    for a,b in zip(old,new):
        assert all(a[t]==b[t] for t in ('epoch','updates','order_sha','samples'))
    assert new[-1]['sha']==hashfile(fits(k)/'final.pt')
    print(k,'3374 matched updates, 47 checkpoints, trainable',p['trainable'])
def proxy(k):
    m=cfg(k);offset=0 if k=='X06' else 6400
    for control in ['G05','G06']:
        a=cfg(control)
        assert all(m[t]==a[t] for t in ('fit','hold','templates','data_sha','dev_sha','loss','sample_seed','lr','eta_min'))
        assert a['args']['scratch'] and a['args']['steps']==6400
        source=rows(fits(control)/'learning.jsonl')
        assert source[-1]['sample_check']==read(fits('X06')/'midpoint.json')['sample']
    log=rows(fits(k)/'learning.jsonl')
    assert m['args']['batch']==12 and m['args']['views']==10 and m['args']['model']=='gain'
    assert m['args']['steps']+offset==m['full_steps']==12800
    assert log[-1]['total_step']==12800 and log[-1]['step']+offset==12800
    if not offset:
        assert m['initial'] is None
        g=rows(fits('G05')/'learning.jsonl')
        for v,t in zip(g,log):assert v['sample_check']==t['sample_check'] and v['step']==t['step']
    else:
        src='G05' if k=='X07' else 'G06'
        assert m['initial']==hashfile(fits(src)/'final.pt')
        tail={t['total_step']:t for t in rows(fits('X06')/'learning.jsonl')}
        for t in log:
            if t['total_step'] in tail:assert tail[t['total_step']]['suffix']==t['sample_check']==t['suffix']
    print(k,'12800 updates, suffix',log[-1]['suffix'][:12],'score',round(log[-1]['score'],5))
def delta():
    info=read(fits('X09')/'fit.json')
    ref=read(fits('J06')/'fit.json')
    assert {k for k in info.keys()|ref.keys() if info.get(k)!=ref.get(k)}<={'samples','dev_samples','config'}
    assert info['config']==hashfile(db/'M07/manifest.json')
    assert hashfile(ROOT/'assets/upstream/source/compact.json')==ref['config']
    actor=read(db/'M07/manifest.json')
    a=read(ROOT/'assets/upstream/source/compact.json')
    for n,b in zip(a,actor):
        if n['name']=='R4':
            n.update(weights=b['weights'],weights_sha256=b['weights_sha256'])
            assert n['weights_sha256']==hashfile(fits('M07')/'final.pt')
        assert n==b
    l=rows(fits('X09')/'learning.jsonl')
    choice=min(l,key=lambda t:t['score'])
    assert l[-1]['step']==6000 and choice==read(fits('X09')/'best.json')
    print('self Delta samples',info['samples'],info['dev_samples'],'best step',choice['step'])


def audit(i):
    k=f'X{i:02d}'; parent=parents[i-4]
    verify=verified(k);r=verify['metrics']
    assert r['n']==64 and r['max_synth']==0 and r['oversize']==0 and r['parent']==parent
    a,j=working(k)
    src=k if i<6 else 'E00' if i<9 else 'M07'
    orig,job=working('E00')
    actor_sha=orig['weights_sha256'] if src=='E00' else hashfile(fits(src)/'final.pt')
    assert a['weights_sha256']==actor_sha
    orig.update(weights=a['weights'],weights_sha256=a['weights_sha256'])
    assert a==orig
    if 6<=i<=8 or i>=10:
        new=k if i<=8 else 'X06'
        job.update(predictor=j['predictor'],sha256=hashfile(fits(new)/'final.pt'))
    if i in (9,10):
        job.update(refiner=j['refiner'],refiner_sha256=hashfile(fits('X09')/'delta.pt'))
    if i==11:
        job.pop('refiner');job.pop('refiner_sha256')
    assert j==job
    if i<6:acting(k)
    elif i<=8:proxy(k)
    elif i==9:delta()
    return r
def calc():
    data=[];contrasts=[];influence=[]
    base=load('E00','hold')[0]
    def subset(r,tiny):
        return [dict(t,sse=sum(q['sse'] for q in t['objects'] if (q['area']<=16)==tiny)) for t in r]
    assert sum(int(q['area']<=16) for t in base for q in t['objects'])==34
    assert sum(len(t['objects']) for t in base)==91
    def tiny(r):return subset(r,True)
    def large(r):return subset(r,False)
    for i,parent in enumerate(parents,4):
        k=f'X{i:02d}'
        m=audit(i)
        l,r=load(k,'hold')
        l0,z=load(parent,'hold')
        aligned(l,base,True);aligned(l0,base,True)
        p=compare(z,r);s=compare(tiny(z),tiny(r));g=compare(tiny(base),tiny(r))
        big=compare(large(z),large(r));b_gain=compare(large(base),large(r))
        assert abs(p['delta']-verified(k)['contrasts'][parent]['delta'])<1e-10
        data.append(dict(arm=k,parent=parent,gain=m['gain'],small=g['delta'],bg=m['bg'],worse=m['worse'],
                         bytes=m['bytes'],edits=m['edits'],decisions=m['choices'],ms=m['ms'],small_diff=s['delta'],
                         small_lo=s['lo'],small_hi=s['hi'],large=b_gain['delta'],large_diff=big['delta'],
                         large_lo=big['lo'],large_hi=big['hi'],**p))
        contrasts.append([vector(z),vector(r)])
        diffs=[]
        for b,a,t in zip(base,z,r):
            ids=lambda v:[(c['id'],c['area']) for c in v['objects']]
            assert ids(b)==ids(a)==ids(t)
            sub=lambda v:sum(u['sse'] for u in v['objects'] if u['area']<=16)
            diffs.append(dict(arm=k,parent=parent,image=t['name'],pixels=t['target'],predicted_pixels=t['predicted'],
                              base_sse=b['sse'],parent_sse=a['sse'],sse=t['sse'],extra_sse=t['sse']-a['sse'],
                              extra_detected=t['pred_sse']-a['pred_sse'],extra_small_sse=sub(t)-sub(a),
                              parent_edits=a['edits'],edits=t['edits'],parent_reason=a['reason'],reason=t['reason'],
                              parent_bytes=a['size'],size=t['size'],identical=a['sha']==t['sha']))
        influence.extend(sorted(diffs,key=lambda v:-v['extra_sse']))
    v=np.array(contrasts)
    rng=np.random.default_rng(1229)
    n=len(base);sample=rng.integers(n,size=(10000,n))
    counts=np.stack([np.bincount(t,minlength=n) for t in sample])
    draw=ratio(counts@v[:,0].T,counts@v[:,1].T)
    obs=np.array([r['delta'] for r in data])
    std=draw.std(0,ddof=1)
    assert min(std)>0
    cut=np.quantile(np.abs((draw-obs)/std).max(1),.95)
    for i,row in enumerate(data):
        low,high=obs[i]-cut*std[i],obs[i]+cut*std[i]
        row.update(cut=cut,joint_lo=low,joint_hi=high,decision='costly' if high<-.10 else ('passes' if low>=-.10 else 'uncertain'))
        assert np.allclose(np.quantile(draw[:,i],[.025,.975]),[row['lo'],row['hi']],rtol=0,atol=1e-10)
        print('{arm} {gain:+.3f} vs {parent} {delta:+.3f} nominal [{lo:+.3f},{hi:+.3f}] joint [{joint_lo:+.3f},{joint_hi:+.3f}], edits {edits:.1f} {decision}'.format(**row))
    save_csv(ROOT/'necessary_hold.csv',data)
    save_csv(ROOT/'necessary_images.csv',influence)
    pairs=[]
    for a,b in [('X09','X01'),('X11','X01'),('X11','M07'),('X11','E00'),('X10','E00'),('X10','M07'),('X06','G01'),('X08','G01'),('X07','G05'),('X04','X05')]:
        v=compare(load(b,'hold')[1],load(a,'hold')[1])
        pairs.append(dict(arm=a,parent=b,**v))
    save_csv(ROOT/'necessary_other.csv',pairs)
if __name__=='__main__':
    if len(sys.argv)>1:audit(int(sys.argv[1]))
    else:calc()

