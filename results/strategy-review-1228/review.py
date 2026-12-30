"""Recompute historical contrasts on archived outcomes. No inference or training."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from statistics import mean
import numpy as np

if not __debug__:
    raise RuntimeError('Run without -O so that evidence checks are enabled.')
HERE = Path(__file__).resolve().parent
E = HERE/'evidence'
D = E/'dynamic-1227'
O = E/'overnight-1227'
R = E/'reduced-followup'
B = E/'r4-block-grpo'
M = E/'roi-markov-1227/g32-v1'
H = E/'roi-dagger30-1228/run1'
N = E/'roi-random-grpo-1228/primary'
SEED, REPS = 122843, 10000
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out', type=Path, default=HERE/'tables')
out = parser.parse_args().out
out.mkdir(exist_ok=True, parents=True)

def readj(p):
    return json.loads(p.read_text(encoding='utf-8'))

def readc(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write(name, data):
    with (out/(name+'.csv')).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, list(data[0]))
        w.writeheader()
        w.writerows(data)

def db(a,b):
    return 10*np.log10(a/b)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def ci(a):
    return list(np.percentile(a,[2.5,97.5]))

def counts(n):
    rng = np.random.default_rng(SEED)
    # Each row samples n images with replacement. All arms share the same rows.
    return rng.multinomial(n, np.repeat(1/n,n), REPS).astype(np.float64)

groups = defaultdict(dict)
by_summary = []
metadata = []
checks = {'seed':SEED, 'paired_image_bootstrap_draws':REPS}
def add(group, key, rows):
    index = {r['name']:r for r in rows}
    assert len(index)==len(rows)>0
    if key in groups[group]:
        # Reused baselines and bridge methods must match the actual delivered file.
        old = groups[group][key]
        assert set(old)==set(index), (group,key)
        for name, a in index.items():
            b = old[name]
            assert (a['size'],a['sse'],a['sha'])==(b['size'],b['sse'],b['sha']), (key,name)
            if 'luma_sha' in a and 'luma_sha' in b:
                assert a['luma_sha']==b['luma_sha']
        checks.setdefault('identical_replicas',[]).append([group,key,len(index)])
        return
    groups[group][key]=index

def load(folder,group,prefix='',joinval=False):
    parts = [folder/'hold',folder/'val'] if joinval else [folder]
    combined = defaultdict(list)
    for part in parts:
        rows = readj(part/'rows.json')
        summary = readj(part/'summary.json')
        by = defaultdict(list)
        for r in rows:
            by[r['method']].append(r)
        assert set(by)==set(summary)
        config = part/'config.json'
        if config.exists():
            c=readj(config)
            assert set(c['names'])=={r['name'] for r in by['L']}
            if part==parts[0]:
                for t in c['config']:
                    metadata.append(dict(source=str(part.relative_to(E)),method=prefix+t['name'],
                        actor=t.get('weights',''),actor_sha=t.get('weights_sha256',''),
                        response=t.get('world_weights',''),response_sha=t.get('world_weights_sha256',''),
                        config=json.dumps(t['config'],ensure_ascii=False,sort_keys=True)))
        for k,records in by.items():
            a=summary[k]
            assert sum(r['size'] for r in records)==a['bytes']
            assert len(records)==a['images']
            assert sum(r['target'] for r in records)==a['target_pixels']
            assert abs(db(255**2*a['target_pixels'],sum(r['sse'] for r in records))-a['target'])<1e-7
            by_summary.append((str(part.relative_to(E)),k))
            combined[k].extend(records)
    for k,rows in combined.items():
        add(group,'L' if k=='L' else prefix+k,rows)

for d,part in [(D,'test/test'),(O,'test_final')]:
    c=readj(d/part/'config.json')
    assert sha(d/'frozen.json')==c['config_sha256']
    assert c['config']==readj(d/'frozen.json')
    checks[d.name+'_frozen_sha256']=c['config_sha256']
    load(d/part,'test664')
load(O/'test_z','test664')
for p,prefix in [(H/'test',''),(N/'N01/test','N01_'),(N/'N02/test','N02_'),(N/'stop0950/primary/test','')]:
    load(p,'test664',prefix)
for name in ('scontrols','flat32','seeds','linseeds'):
    load(D/name,'dev80',joinval=True)
for name in ('holdState_out','holdAP_out','holdRound_out'):
    load(M/name,'dev64')

frozen={r['name']:r for r in readj(D/'frozen.json')}
linear=readj(D/'linear/config.json')
assert linear['initial']==frozen['Distill24']['weights_sha256']
assert linear['teacher']==frozen['Teacher4']['weights_sha256']==frozen['C32']['weights_sha256']
assert len({frozen[k]['weights_sha256'] for k in ['Plain24','S24','S32','R2','R4']})==1
assert len({frozen[k]['world_weights_sha256'] for k in ['Rule24','S24','Teacher4','R2','R4']})==1
assert readj(D/'fixrl1729/config.json')['args']['constant'] is True
assert set(groups['dev64']['L']).issubset(groups['dev80']['L'])
assert set(groups['dev80']['L']).isdisjoint(groups['test664']['L'])
for name, rec in groups['dev64']['L'].items():
    assert groups['dev80']['L'][name]['sha']==rec['sha']
checks['dev64_nested_in_dev80']=True
checks['dev80_disjoint_from_test664']=True
checks['linear_from_distill']=linear['initial']
checks['old_teacher_sha256']=linear['teacher']
checks['student_sha256']=frozen['R4']['weights_sha256']
checks['summary_matches']=len(by_summary)
write('configs',metadata)

for q in ['roi-analysis','sparse-analysis']:
    recs = defaultdict(list)
    for r in readc(R/q/'per-image.csv'):
        recs[r['method']].append(dict(name=r['name'],sha=r['sha256'],size=int(r['bytes']),
            sse=float(r['target_sse']),edits=float(r['edits']),seconds=float(r['ms'])/1000,
            reconstructions=int(r['calls'])))
    for r in readc(R/q/'summary.csv'):
        k=r['method']
        add('test664',k,recs[k])
        assert sum(d['size'] for d in recs[k])==int(r['bytes'])
        assert abs(db(sum(d['sse'] for d in recs['L']),sum(d['sse'] for d in recs[k]))-float(r['gain_dB']))<1e-7
cross=defaultdict(list)
for r in readc(B/'pipeline-report/per-image.csv'):
    n=r['name']
    assert abs(float(r['L_sse'])-groups['dev64']['L'][n]['sse'])<1e-6
    cross[r['method']].append(dict(name=n,sse=float(r['sse']),size=int(r['bytes']),edits=float(r['edits'])))
for k,rows in cross.items():
    add('dev64',k,rows)
cov=readc(B/'pipeline-report/coverage.csv')
checks['OO_available_first']=sum(r['OO_in_Z']=='True' for r in cov)
checks['ZZ_matches_OO_first']=sum(r['ZZ_matches_OO']=='True' for r in cov)


pairs={
'test664':[
('C16_rule','C16_bc'), ('C16_bc','C16'),('C16_rule','C16'),('C16','C16_two'),
('C32_rule','C32_bc'),('C32_bc','C32'),('C32_rule','C32'),
('G32_rule','G32_bc'),('G32_bc','G32'),('G32_rule','G32'),('G32','G32_wide'),
('C32','G32_wide'),('C32','Teacher4'),('Teacher4','R4'),('G32','R4'),('Z16','R4'),
('Rule24','Init24'),('Rule24','Teacher24'),('Teacher24','S24'),('Rule24','S24'),
('Init24','Distill24'),('Distill24','Log24'),('Distill24','S24'),('Log24','S24'),
('Static24','S24'),('Plain16','S16'),('Plain24','S24'),('S8','S16'),('S16','S24'),
('S24','S32'),('S32','R2'),('R2','R4'),('S32','R4'),('S24','R4'),('Rule24','R4'),
('S24','Seed2718'),('S24','Seed3141'),
('S24','S24_roi_ref'),('R2','R2_roi_ref'),('R4','R4_roi_ref'),
('S24_roi_zero_proxy','S24_roi_one'),('S24_roi_one','S24_roi_ref'),
('R2_roi_zero_split','R2_roi_one'),('R2_roi_one','R2_roi_two'),('R2_roi_two','R2_roi_ref'),
('R4_roi_zero_scaled','R4_roi_one_joint'),('R4_roi_one','R4_roi_one_joint'),
('R4_roi_one','R4_roi_two'),('R4_roi_one_joint','R4_roi_two'),
('R4_roi_two','R4_roi_three'),('R4_roi_three','R4_roi_four'),('R4_roi_four','R4_roi_ref'),
('R4_roi_two','R4_roi_four'),('R4_roi_two','R4_roi_ref'),('R4_roi_one','R4_roi_four'),
('R4_roi_three_blocks','R4_roi_three'),('R2_roi_one','R4_roi_one'),('R2_roi_two','R4_roi_two'),
('R2_roi_two','R4_roi_four'),('R2_roi_zero_split','R4_roi_zero_scaled'),
('R4_roi_zero_scaled','R4_roi_sparse'),('R2_roi_zero_split','R2_roi_sparse'),
('P_8','P_32'),('P_32','R05_32'),('P_32','R06_32'),('P_32','N01_Best_32'),
('P_32','N02_Best_32'),('N01_Best_32','N02_Best_32'),('S30_32','S240_32')],
'dev80':[
('F0','T0'),('T0','L0'),('F0','L0'),('G0','C0'),('C0','R0'),('G0','R0'),
('F0','G0'),('L0','R0'),('D0','L0'),('D1','L1'),('G1','R1'),('C1','R1'),
('R0','R1'),('G0','G1')]+[(s+a,s+b) for s in 'ABC' for a,b in [('BC','Flat'),('Flat','Score'),('R4fix','R4')]]
+[(a+'d24',b+'24') for a,b in zip(['align','seed2718','seed3141'],['linear','lin2718','lin3141'])]
+[(a+'g24',b+'24') for a,b in zip(['align','seed2718','seed3141'],['linear','lin2718','lin3141'])],
'dev64':[('C_32','A_32'),('A_32','AP_32'),('A_32','M_32'),('A_32','D_32'),('R_32','P_32'),
('ZZ','OZ'),('ZZ','ZO'),('OZ','OO'),('ZO','OO'),('ZZ','OO')]
}
methods,comparisons,factors=[],[],[]
for group,d in groups.items():
    names=sorted(d['L'])
    keys=list(d)
    n=len(names)
    assert n==int(group.replace('dev','').replace('test','')) and all(set(v)==set(names) for v in d.values())
    records={k:[d[k][i] for i in names] for k in keys}
    sse=np.array([[x['sse'] for x in records[k]] for k in keys],dtype=float).T
    assert np.isfinite(sse).all() and sse.min()>=0
    gt=sum(x['target'] for x in records['L'])
    sims=counts(n)@sse
    sums=np.sum(sse,axis=0)
    loo=sums-sse
    lengths=np.array([[x['size'] for x in records[k]] for k in keys])
    for i,k in enumerate(keys):
        method=records[k]
        over=int(np.sum(lengths[i]>lengths[0]))
        assert over==0, (group,k,over)
        assert all('target' not in r or r['target']==base['target'] for r,base in zip(method,records['L']))
        lower,upper=ci(db(sims[:,0],sims[:,i]))
        def avg(field,scale=1):
            return mean(r[field] for r in method)*scale if all(r.get(field) is not None for r in method) else ''
        changed=sum(r['sha']!=base['sha'] for r,base in zip(method,records['L'])) if 'sha' in method[0] else ''
        methods.append(dict(split=group,method=k,N=n,gt_pixels=gt,bytes=int(lengths[i].sum()),over_L=over,
            changed_files=changed,total_SSE=sums[i],target_dB=db(gt*255**2,sums[i]),
            gain_dB=db(sums[0],sums[i]),lo=lower,hi=upper,better=int(np.sum(sse[:,i]<sse[:,0])),
            worse=int(np.sum(sse[:,i]>sse[:,0])),mean_edits=avg('edits'),
            mean_gs=avg('reconstructions'),archived_ms=avg('seconds',1000)))
    for a,b in pairs[group]:
        i,j=keys.index(a),keys.index(b)
        low,high=ci(db(sims[:,i],sims[:,j]))
        delta=db(sums[i],sums[j])
        per=db(loo[:,i],loo[:,j])
        w,l,t=[int(f(sse[:,i],sse[:,j]).sum()) for f in (np.greater,np.less,np.equal)]
        assert w+l+t==n
        comparisons.append(dict(split=group,before=a,after=b,gain_before=db(sums[0],sums[i]),gain_after=db(sums[0],sums[j]),
            delta_dB=delta,lo=low,hi=high,better=w,worse=l,tied=t,loo_min=per.min(),loo_max=per.max(),
            most_influential=names[int(np.argmax(abs(per-delta)))],sse_reduction_pct=100*(1-sums[j]/sums[i])))
    def factor(label,arms):
        def contrast(table):
            return sum(w*db(table[...,keys.index(a)],table[...,keys.index(b)]) for a,b,w in arms)
        low,high=ci(contrast(sims))
        factors.append(dict(split=group,factor=label,delta_dB=contrast(sums),lo=low,hi=high,
            loo_min=contrast(loo).min(),loo_max=contrast(loo).max(),contrasts=json.dumps(arms)))
    if group=='dev64':
        factor('scoring', [('ZZ','ZO',0.5),('OZ','OO',0.5)])
        factor('proposal',[('ZZ','OZ',0.5),('ZO','OO',0.5)])
        factor('interaction',[('OZ','OO',1),('ZZ','ZO',-1)])
    if group=='test664':
        factor('rounds_interaction',[('R2_roi_two','R4_roi_four',1),('R2_roi_one','R4_roi_one',-1)])
        factor('extra_truth_same_initial',[('R2_roi_two','R4_roi_two',1),('R2_roi_one','R4_roi_one',-1)])
    if group=='dev80':
        factor('actor_interaction',[('G0','R0',1),('F0','L0',-1)])
write('methods',methods)
write('contrasts',comparisons)
write('factors',factors)


# Post-hoc heterogeneity checks. Stratify only on the common pre-edit L.
arm=groups['test664']
names=sorted(arm['L'])
def field(k,f):
    return np.array([arm[k][n][f] for n in names],dtype=float)
base=field('L','sse')
area=field('L','target')
strata=[]
for a,b in [('G32_bc','G32'),('C32_bc','C32'),('C16_bc','C16'),('Rule24','S24'),
            ('Static24','S24'),('Init24','Distill24'),('Distill24','S24'),('Teacher4','R4'),
            ('S32','R4'),('R4_roi_zero_scaled','R4_roi_one_joint'),('R4_roi_one','R4_roi_two')]:
    start,end=field(a,'sse'),field(b,'sse')
    assert start.min()>0 and end.min()>0
    for measure,x in [('L_SSE',base),('L_MSE',base/area),('GT_pixels',area)]:
        for q,idx in enumerate([np.arange(664)]+np.split(np.argsort(x,kind='stable'),4)):
            delta=db(start[idx],end[idx])
            strata.append(dict(before=a,after=b,measure=measure,quartile='all' if q==0 else q,N=len(idx),
                min_value=x[idx].min(),max_value=x[idx].max(),delta_dB=db(start[idx].sum(),end[idx].sum()),
                mean_image_dB=delta.mean(),median_image_dB=np.median(delta),better=int(sum(delta>0)),
                worse=int(sum(delta<0)),ties=int(sum(delta==0)),net_SSE_saved=(start[idx]-end[idx]).sum(),
                SSE_before_fraction=start[idx].sum()/start.sum()))
write('strata',strata)

# Saturday probes did not enforce the same length guarantee. Keep separate.
early=[]
for p in sorted(E.glob('**/test32*/summary.json')):
    summ=readj(p)
    for k,r in summ.items():
        early.append(dict(run=str(p.parent.relative_to(E)),method=k,n=r['images'],over_L=r['over'],
            gain_dB=r['target_psnr']-summ['L']['target_psnr']))
for name in ('seq32','steps32'):
    by=defaultdict(dict)
    for r in readj(E/name/'test32.json'):
        by[r['method']][r['name']]=r
    def total(k):
        return sum(v['sse'] for v in by[k].values())
    for k,r in by.items():
        assert set(r)==set(by['L'])
        early.append(dict(run=name,method=k,n=len(r),over_L=sum(r[i]['size']>by['L'][i]['size'] for i in r),
            gain_dB=db(total('L'),total(k))))
write('early32',early)
rl=[]
for p in sorted(N.glob('*/test/summary.json')):
    ss=readj(p)
    for k,r in ss.items():
        if k=='L':continue
        assert r['images']==664 and abs(ss['L']['target']-db(255**2*sum(area),sum(base)))<1e-8
        rl.append(dict(run=p.parent.parent.name,method=k,gain_dB=r['target']-ss['L']['target'],
            bytes=r['bytes'],paired_data=(p.parent/'rows.json').exists()))
write('dagger_variants',rl)
block=[]
e=readc(B/'checks/epoch-objectives.csv')
for k in sorted({r['arm'] for r in e}):
    run={int(r['epoch']):r for r in e if r['arm']==k}
    best=max((i for i in run if i>0),key=lambda i:float(run[i]['GT_gain_dB']))
    block.append(dict(arm=k,start=run[0]['GT_gain_dB'],best_nonzero=best,best_gain=run[best]['GT_gain_dB'],
        best_delta=run[best]['GT_change_dB'],end_epoch=max(run),end_gain=run[max(run)]['GT_gain_dB']))
write('block',block)


# Fixed Z states, objective only. Pair at image level, never at action level.
def ztable(folder):
    rows=[r for r in readc(E/folder/'states.csv') if r.get('fold','hold')=='hold']
    t={(r['name'],int(r['step'])):r for r in rows}
    assert len(rows)==len(t)==128
    return t
za,zd,zh,zr,zs=map(ztable,['z-align/fit','z-dense/eval','z-hard/eval','z-residual/eval','z-split/eval'])
keys=sorted(za)
assert all(sorted(x)==keys for x in (zd,zh,zr,zs))
ids=sorted({k[0] for k in keys})
assert keys==[(i,j) for i in ids for j in range(1,17)]
assert set(ids).issubset(groups['dev64']['L'])
def zcol(table,k):
    return np.array([float(table[i][k]) for i in keys]).reshape(8,16)
def match(left,right,x,y):
    for suffix in ['choice','gain']:
        assert np.allclose(zcol(left,x+'_'+suffix),zcol(right,y+'_'+suffix),atol=1e-6,rtol=0)
match(za,zh,'new','ce')
match(zd,zh,'dense','dense')
match(zh,zr,'hard','actor_A')
match(zh,zs,'hard','A')
checks['Z_hold_images_in_dev64']=ids
checks['Z_identical_controls']=['new=CE','dense','hard=residual_A=split_A']
scores={
 'copy_Z':zcol(za,'old_gain'), 'CE':zcol(zh,'ce_gain'), 'dense':zcol(zh,'dense_gain'),
 'hard':zcol(zh,'hard_gain'), 'true_residual_B':zcol(zr,'actor_B_gain'),
 'recompute_C':zcol(zr,'actor_C_gain'), 'swap_S':zcol(zs,'S_gain'),
 'frozen_F':zcol(zs,'F_gain'),'joint_J':zcol(zs,'J_gain'),
 'original_Z24':zcol(zh,'z24_gain'),'oracle_144':zcol(zh,'oracle'),'proxy_rule':zcol(za,'proxy_gain')}
acc={'hard':zcol(zs,'A_accuracy'),'true_residual_B':zcol(zr,'B_accuracy'),
    'recompute_C':zcol(zr,'C_accuracy'),'swap_S':zcol(zs,'S_accuracy'),
    'frozen_F':zcol(zs,'F_accuracy'),'joint_J':zcol(zs,'J_accuracy')}
zstats,zpairs=[],[]
for span,sl in [('all',slice(None)),('1-4',slice(0,4)),('5-8',slice(4,8)),('9-16',slice(8,None))]:
    for name,score in scores.items():
        data=score[:,sl]
        zstats.append(dict(span=span,method=name,n=data.size,mean_gain=data.mean(),negative=int((data<0).sum()),
            positive=int((data>0).sum()),zero=int((data==0).sum()),
            distortion_sign_accuracy=acc[name][:,sl].mean() if name in acc else ''))
    for a,b in [('copy_Z','CE'),('CE','dense'),('CE','hard'),('dense','hard'),('hard','true_residual_B'),
                ('true_residual_B','recompute_C'),('hard','swap_S'),('frozen_F','joint_J'),('hard','joint_J')]:
        diff=scores[b][:,sl]-scores[a][:,sl]
        delta=diff.mean(axis=1)
        loo=(delta.sum()-delta)/7
        lower,upper=ci(counts(8)@delta/8)
        i=int(np.argmax(abs(loo-delta.mean())))
        zpairs.append(dict(span=span,before=a,after=b,delta=delta.mean(),lo=lower,hi=upper,
            better_images=int((delta>0).sum()),worse_images=int((delta<0).sum()),tied_images=int((delta==0).sum()),
            loo_min=loo.min(),loo_max=loo.max(),most_influential=ids[i],without_influential=loo[i]))
write('z_scores',zstats)
write('z_contrasts',zpairs)
late=(scores['joint_J']-scores['frozen_F'])[:,8:]
i,j=np.unravel_index(late.argmax(),late.shape)
checks['Z_late_joint_minus_frozen']={'best_image':ids[i],'step':int(j)+9,'best_change':float(late[i,j]),
    'total_change':float(late.sum()),'without_image':float(np.delete(late,i,axis=0).mean())}
checks['n_methods_by_split']={k:len(d) for k,d in groups.items()}
checks['no_file_larger_than_L']=True
checks['n_main_records']=sum(int(m['N']) for m in methods)
checks['n_contrasts']=len(comparisons)
checks['linear_grpo_high_half_share']=float(sum(float(s['net_SSE_saved']) for s in strata
    if s['measure']=='L_SSE' and s['before']=='Distill24' and s['quartile'] in [3,4])/(field('Distill24','sse')-field('S24','sse')).sum())
# Check actual checkpoint identities. The best BC checkpoint and its last epoch differ.
jobs=[O/'actor_exact',D/'align',D/'linear',D/'fixrl1729',D/'lin2718',D/'lin3141']
available={t['weights_sha256']:t['weights'] for root in [D,O] for t in readj(root/'frozen.json') if t.get('weights')}
checkpoints=[]
for p in jobs:
    runs=defaultdict(list)
    for line in (p/'metrics.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['stage']!='teacher':
            runs[r['stage']].append(r)
    for stage,epochs in runs.items():
        best=max(epochs,key=lambda r:r.get('score',0))
        def digest(r):
            return r.get('sha') or r.get('sha256') or ''
        checkpoints.append(dict(job=str(p.relative_to(E)),stage=stage,final_epoch=epochs[-1]['epoch'],
            best_epoch=best['epoch'],selected=available.get(digest(best),''),best_digest=digest(best),
            last_digest=digest(epochs[-1])))
assert all(v in {r['best_digest'] for r in checkpoints} for v in available)
write('checkpoints',checkpoints)
def combined(src,method):
    sums=[]; totals=[]; ids=[]
    for split in ['hold','val']:
        path=O/(src+'_'+split)
        config=readj(path/'config.json')
        ids+=config['names']
        cfg=next(v for v in config['config'] if v['name']==method)
        data=readj(path/'summary.json')
        assert len(config['names'])==data['L']['images']
        assert data['L']['target_pixels']==data[method]['target_pixels']
        def unscale(k):
            return data[k]['target_pixels']*10**(-data[k]['target']/10)
        sums.append(unscale('L'))
        totals.append(unscale(method))
    assert sorted(ids)==sorted(groups['dev80']['L'])
    return db(sum(sums),sum(totals)),cfg
continued=[]
for prefix in ['g','c']:
    for seed,letter in [(1729,'a'),(2718,'b'),(3141,'c')]:
        if prefix=='c' and seed==1729:
            continue   # no matched 64+8 config in these seed summaries
        a,b=prefix+letter+'_end',prefix+letter+'_rl'
        x,ca=combined('seeds',a)
        if seed==1729:
            b='g_standard'
            y,cb=combined('spatial',b)
            assert cb['weights_sha256']==linear['teacher']
            assert ca['weights_sha256']==next(r['last_digest'] for r in checkpoints if r['stage']=='bc')
        else:
            y,cb=combined('seeds',b)
        assert ca['config']=={k:v for k,v in cb['config'].items() if k!='spatial' or v!='standard'}
        assert ca['templates_sha256']==cb['templates_sha256'] and ca['world_weights_sha256']==cb['world_weights_sha256']
        continued.append(dict(world=ca['config']['world'],seed=seed,n=80,pre=a,post=b,bc18=x,grpo=y,
            delta_dB=y-x,bc_checkpoint=ca['weights'],rl_checkpoint=cb['weights']))
write('old_seeds',continued)


# Source names/digests are snapshots of the current checkout, not recovered old code.
current=readj(E/'workspace_sources.json')
source_rows=[]
for p in [D/'test/test',O/'test_final',O/'actor_exact',D/'linear',D/'align',D/'fixrl1729']:
    for k,h in readj(p/'config.json')['source'].items():
        src=current[k]
        source_rows.append(dict(run=str(p.relative_to(E)),file=src['path'],same=(h==src['sha256']),
            recorded=h,workspace=src['sha256']))
assert all(r['same'] for r in source_rows if r['run']=='dynamic-1227/test/test')
write('sources',source_rows)


(out/'checks.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2, sort_keys=True)+'\n',encoding='utf8')
print('Verified',checks['n_main_records'],'method/image records,',len(comparisons),
      'paired dB contrasts,',len(zpairs),'fixed-state contrasts.')


