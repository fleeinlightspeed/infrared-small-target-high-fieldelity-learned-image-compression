"""Verify the chosen streams, open every packet and explain byte differences.
This program requires Python and NumPy only. Re-decoding pixels is a separate check.
"""
import hashlib,struct,csv,json
from pathlib import Path
from collections import Counter
from analyze import root,load,run,output,aggregate,v,ci,ps
import numpy as np
import sys
def parts(p,meta):
    data=p.read_bytes()
    assert len(data)==meta['size'] and hashlib.sha256(data).hexdigest()==meta['sha']
    magic=data[:4]
    assert magic in (b'CEL1',b'FLX1',b'CEB1',b'BHP1')
    overhead=5 if magic.startswith(b'CE') else 0
    if overhead:
        dy,i=struct.unpack_from('>fb',data,4)
        assert i==meta['zidx'] and dy==float(np.float32(meta['dy']))
    else:assert meta['zidx']==0 and meta['dy']==1
    h,w,a,b,side,z=struct.unpack_from('>6I',data,4+overhead)
    assert (h,w,a,b)==(256,256,4,4)
    y=len(data)-28-overhead-side-z
    assert z>0 and y>0
    return dict(magic=magic.decode(),head=28,side=side,step_info=overhead,zbytes=z,ybytes=y)
def check_tag(tag,names):
    path=run/tag
    chosen=json.loads((path/'chosen.json').read_text())
    rec=load(tag)
    dist={}
    with open(path/'dists.csv',encoding='utf-8-sig')as f:
        for a in csv.DictReader(f):
            key=(a['name'],a['kind'])
            assert key not in dist and a['sha']==rec[key[1]][key[0]]['sha']
            dist[key]=float(a['dists'])
    obj={}
    with open(path/'objects.csv',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            key=(row['name'],row['kind'])
            obj.setdefault(key,[]).append((int(row['area']),float(row['mse']),int(row['hit'])))
    pool=[];data={}
    for n in names:
        pick=chosen[n];base=pick['base'];best=pick['cap']
        seen=[];terminal=[];run_time=0;repack=0
        keys=set()
        for p in sorted((path/'packets').glob(n[:-4]+'_z*.json')):
            cfg=json.loads(p.read_text())
            assert cfg['name']==n and cfg['base']['sha']==base['sha'] and cfg['config']['split']=='test'
            last=cfg['trial'][-1]
            assert last['step']==cfg['config']['steps']
            assert last['zidx'] not in keys
            keys.add(last['zidx'])
            terminal.append(last);run_time+=last['time']
            for sample in cfg['trial']:
                vals=parts(path/'packets'/sample['stream'],sample)
                repack+=sample.get('packtime',0.)
                if 'weight_score' in sample:assert np.isclose(sample['weight_score'],sample['score'],rtol=.001,atol=.25)
                over=sample['size']>base['size']
                cost_ok=sample['all_sse']<=1.01*base['all_sse']
                pred_ok=sample['score']<base['score']
                if cost_ok and not over:seen.append(sample)
                pool.append(dict(tag=tag,name=n,delta_bytes=sample['size']-base['size'],step=sample['step'],zidx=sample['zidx'],
                        dy=sample['dy'],dz=sample['dz'],bytes=sample['size'],size_ok=int(not over),error_ok=int(cost_ok),
                        pred_better=int(pred_ok),full_ratio=sample['all_sse']/base['all_sse'],pred_ratio=sample['score']/base['score'],
                        raw=int(sample['stream']==pick['raw']['stream']),cap=int(sample['stream']==best['stream']),
                        est_y=sample.get('est_y',''),est_z=sample.get('est_z',''),est_base=sample.get('base_bits',''),**vals))
        assert keys==set(map(int,cfg['config'].get('grid','0').split(',')))
        assert pick['raw']['objective']==min(t['objective']for t in terminal)
        assert (best['score'],best['size'])==min((a['score'],a['size'])for a in seen+[base])
        assert best['size']<=base['size'] and best['all_sse']<=1.01*base['all_sse']
        for kind,item in pick.items():
            key=(n,kind);entry=rec[kind][n]
            assert entry['sha']==item['sha'] and entry['bytes']==item['size']
            vals=parts(path/'packets'/item['stream'],item)
            assert len(obj[key])==entry['object_count'] and sum(x[0]for x in obj[key])==entry['target_px']
            assert abs(sum(x*y for x,y,_ in obj[key])-entry['target_sse'])<1e-5
            assert np.isclose(sum(y for x,y,_ in obj[key]),entry['instance_mse_sum'])
            assert np.isfinite(dist[key])
            data.setdefault(kind,[]).append(dict(name=n,dists=dist[key],byte_count=item['size'],
                t_opt=run_time,t_verify=repack,dy=item['dy'],dz=item['dz'],step=item['step'],pts=entry['target_px'],
                tgt=ps(entry['target_sse'],entry['target_px']),background=ps(entry['bg_sse'],65536-entry['target_px']),
                inst_err=entry['instance_mse_sum'],sse=entry['target_sse'],err_factor=item['all_sse']/base['all_sse'],
                w_factor=item['score']/base['score'],**vals))
    return data,pool
def run_audit(dest,tags):
    path=root/'tables'/dest
    stat=json.loads((path/'stats.json').read_text())
    names=stat['names'];n=len(names);arch=stat['rows'][0]['label']
    idx=np.random.default_rng(20261226).integers(0,n,size=(5000,n))
    total={};pool=[]
    for tag in tags:
        g,t=check_tag(tag,names);pool.extend(t)
        if arch in total:
            assert all(np.array_equal(v(total[arch],k),v(g['base'],k)) for k in ('dists','byte_count','tgt','background'))
        else:
            total[arch]=[dict(a,t_opt=0.,t_verify=0.) for a in g['base']]
        for key in g:
            if key=='base' or (tag=='Zlocal' and key=='cap'):continue
            total[tag+'_'+key]=g[key]
    assert list(total)==[row['label']for row in stat['rows']]
    rows=[];long=[]
    for label,group in total.items():
        a=total[arch];dd=v(group,'dists')-v(a,'dists')
        uncertainty=ci(dd[idx].mean(1)) if n>1 else [None]*2
        di=10*np.log10(v(a,'inst_err').sum()/v(group,'inst_err').sum())
        di_ci=ci(10*np.log10(v(a,'inst_err')[idx].sum(1)/v(group,'inst_err')[idx].sum(1))) if n>1 else [None]*2
        row=dict(label=label,n=n,dists=v(group,'dists').mean(),dists_delta=dd.mean(),dists_lo=uncertainty[0],dists_hi=uncertainty[1],
            inst_gain=di,inst_lo=di_ci[0],inst_hi=di_ci[1],t_opt_mean=v(group,'t_opt').mean(),t_opt_median=float(np.median(v(group,'t_opt'))),
            t_verify_mean=v(group,'t_verify').mean(),sse_bad=int((v(group,'err_factor')>1.01).sum()),
            pred_better=int((v(group,'w_factor')<1.-1e-7).sum()))
        for k in ('head','side','step_info','zbytes','ybytes','byte_count'):
            row[k]=int(v(group,k).sum());row[k+'_diff']=int(v(group,k).sum()-v(a,k).sum())
        assert row['byte_count']==sum(row[k]for k in ('head','side','step_info','zbytes','ybytes'))
        rows.append(row)
        for record in group:long.append(dict(label=label,**record))
    output(path/'audit.csv',rows);output(path/'decoded.csv',long);output(path/'candidates.csv',pool)
    status=dict(groups=len(tags),n=n,n_candidates=len(pool),n_outcomes=len(long),rows=rows)
    (path/'audit.json').write_text(json.dumps(status,indent=1,allow_nan=False))
    print('Validated selection, component sizes, checksums, DISTS joins and object sums.',len(pool),'candidates',n,'images')
if __name__=='__main__':run_audit(sys.argv[1],sys.argv[2:])
