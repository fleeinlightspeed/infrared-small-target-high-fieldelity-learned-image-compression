"""Do not pool devices. Quantify variability at matched hard checkpoints."""
from analyze import *
from extra import read
import argparse
tags=['L100_gao','L100_naive','L100_li02','L100_li','Zlocal']
def analyze(out,ref,other,n):
    dirs=[root/ref,root/other]
    paths=[p.parents[1] for p in dirs]
    meta=[json.loads((p/'stats.json').read_text())for p in dirs]
    assert n>=2 and min(len(m['names'])for m in meta)>=n
    names=meta[0]['names'][:n]
    assert meta[1]['names'][:n]==names
    idx=np.random.default_rng(20261226).integers(0,n,size=(5000,n))
    per=[];rows=[]
    for tag in tags:
        d=[]
        for p in dirs:
            files=p/'evaluated'/tag
            if not files.exists():files=p.parents[1]/'runs'/tag
            d.append({(r['name'],r['kind']):r for r in read(files/'results.csv')})
        for k in ['base','raw','cap']:
            if k=='base' and tag!=tags[0]:continue
            if k=='cap' and tag=='Zlocal':continue
            label='L' if k=='base' else tag+'_'+k
            pair=[[rec[(nm,k)]for nm in names] for rec in d]
            for a,b in zip(*pair):
                assert a['name']==b['name'] and a['target_px']==b['target_px'] and a['object_count']==b['object_count']
                per.append(dict(label=label,name=a['name'],match=int(a['sha']==b['sha']),
                    bytes_ref=int(a['bytes']),bytes_other=int(b['bytes']),
                    step_ref=a['step'],step_other=b['step'],delta_db=10*math.log10(float(a['target_sse'])/float(b['target_sse']))))
            full=[np.array([float(j['target_sse'])for j in data])for data in pair]
            areas=sum(int(i['target_px']) for i in pair[0])
            r0,r1=[sum(int(j['bytes'])for j in data)for data in pair]
            aa,bb=full
            lo,hi=ci(10*np.log10(aa[idx].sum(1)/bb[idx].sum(1)))
            rows.append(dict(label=label,ref=ref,other=other,n=n,same_packets=sum(x['match']for x in per[-n:]),
                same_step=sum(x['step_ref']==x['step_other']for x in per[-n:]),
                ref_target=ps(aa.sum(),areas),other_target=ps(bb.sum(),areas),
                delta_db=10*np.log10(aa.sum()/bb.sum()),lo=lo,hi=hi,median_absolute_db=float(np.median(np.abs(10*np.log10(aa/bb)))),
                ref_bpp=8*r0/(n*65536),other_bpp=8*r1/(n*65536),delta_pct=(r1/r0-1)*100))
    det=[]
    for t in tags[:-1]:
        for n0 in names:
            stem=n0[:-4]
            files=[p/'runs'/t for p in paths]
            q=[json.loads((p/(stem+'_z+0.json')).read_text())for p in files]
            assert q[0]['seed']==q[1]['seed']
            for a,b in zip(q[0]['results'],q[1]['results']):
                step=a['step'];assert step==b['step']
                v=stem+'_z+0_s'+str(step)
                buf=[(p/'packets'/(v+'.bin')).read_bytes()for p in files]
                with np.load(files[0]/(v+'.npz'),allow_pickle=False)as s,np.load(files[1]/(v+'.npz'),allow_pickle=False)as z:
                    det.append(dict(tag=t,name=n0,step=step,exact=int(buf[0]==buf[1]),
                        main_diff=int(np.count_nonzero(s['q']!=z['q'])),hyper_diff=int(np.count_nonzero(s['r']!=z['r'])),
                        dy_delta=float(z['dy']-s['dy'])))
    out=root/'tables'/out;out.mkdir(exist_ok=True,parents=True)
    for f,stats in [('compare',rows),('frames',per),('steps',det)]:output(out/(f+'.csv'),stats)
    (out/'compare.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
    print(out.name,n,'frames',sum(r['exact']for r in det),'/',len(det),'identical SGA packets')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out');p.add_argument('ref');p.add_argument('other');p.add_argument('n',type=int)
    analyze(**vars(p.parse_args()))
