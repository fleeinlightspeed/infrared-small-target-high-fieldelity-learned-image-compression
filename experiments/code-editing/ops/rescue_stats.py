"""Audit an add-on cue against the frozen single detector run, including unchanged images."""
from analyze import *
from extra import read
import zipfile,struct,argparse
from confirm_values import compare
from collections import defaultdict
def readj(f):return json.loads(f.read_text())
def population(split):
    hints=readj(root/'inputs'/('rescue_'+split+'.json'))
    assert list(hints)==(root/'inputs'/(split+'.txt')).read_text().splitlines()[:len(hints)]
    assert len(hints)==(16 if split=='train'else 664)
    prior=run/('TrPair32'if split=='train'else 'TPair32')
    names=[k for k,r in hints.items() if r['components']]
    if split=='train':names.insert(0,next(k for k,r in hints.items()if not r['components']))
    area=run/('Rescue_'+split)
    assert {f.stem+'.png'for f in area.glob('*.json')}==set(names)
    rows={}
    for k in names:
        stem=k[:-4]
        h=hints[k];r=readj(area/(stem+'.json'))
        p=prior/'packets'
        ref=readj(p/(stem+'_z+0.json'))
        assert r['split']==ref['config']['split']==split and r['name']==k
        assert h['components']==r['components'] and h['extra']==r['added'] and r['dna']==h['sha']
        assert ref['trial'][0]['sha']==r['primary']['sha']and ref['base']['sha']==r['base']['sha']
        clean=area/(stem+'.npz')
        assert hashlib.sha256(clean.read_bytes()).hexdigest()==r['sha_npz']
        with np.load(clean,allow_pickle=False)as a,np.load(prior/(stem+'_z+0_s32.npz'),allow_pickle=False)as b:
            assert np.array_equal(a['r'],b['r'])and a['q'].shape==b['q'].shape==(320,16,16)
            assert float(a['dy'])==1. and int(a['idx'])==0
        tr=r['trace'];assert tr['tries']<=12 and 0<=len(tr['trajectory'])<=32
        assert all(s['searched']==24 for s in tr['trajectory'])
        for tag,f in [('base',p/(stem+'_base.bin')),('primary',p/ref['trial'][0]['stream']),('direct',area/(stem+'.bin'))]:
            data=f.read_bytes();t=r[tag]
            assert len(data)==t['size']<=r['base']['size'] and hashlib.sha256(data).hexdigest()==t['sha']
            assert data[:4]==b'FLX1' and struct.unpack_from('>4I',data,4)==(256,256,4,4)
            assert 0<=t['all_sse']<=1.01*r['base']['all_sse']
        assert r['direct']['score']<=r['base']['score']
        assert r['preferred']==min(('primary','direct'),key=lambda key:(r[key]['score'],r[key]['size']))
        if not r['components']:assert r['direct']==r['primary']
        rows[k]=r
    print(split,'new paths',len(rows),'verified bytes, hyperpriors and score comparisons')
    return hints,rows
def study(check):
    population('train')
    hints,rerun=population('test')
    folder=root/'tables/rescue'
    source=root/'tables/joint664/evaluated'
    evidence=readj(folder/'overlaps.json')
    assert [row['name']for row in evidence]==list(hints)
    review={r['name']:r for r in readj(folder/'decoded.json')}
    assert list(rerun)==list(review)
    labels=('A','L','Z','Pair32','direct','selected')
    images={};obs={};facts=[];errors=[]
    for key,tag,kind in [('A','originalA','base'),('L','TPair32','base'),('Z','Zlocal','raw'),('Pair32','TPair32','raw')]:
        path=(run if key=='A'else source)/tag
        images[key]={r['name']:r for r in read(path/'results.csv') if r['kind']==kind}
        assert list(images[key])==list(hints)
        obs[key]=defaultdict(list)
        for r in read(path/'objects.csv'):
            if r['kind']==kind:obs[key][r['name']].append(dict(area=int(r['area']),obj=int(r['obj']),mse=float(r['mse']),hit=int(r['hit'])))
    counts=Counter()
    for i,foot in enumerate(evidence):
        name=foot['name'];info=hints[name];base=images['L'][name]
        original=obs['L'][name]
        assert len(original)==foot['objects'] and sum(q['area']for q in original)==foot['count']
        assert [q['obj']for q in original if q['hit']]==foot['primary']
        assert len(foot['details'])==info['components']
        assert sum(q['size']for q in foot['details'])==len(info['extra'])
        assert sorted(set(a for x in foot['details']for a in x['targets']))==foot['extra']
        assert set(foot['primary'])<=set(foot['inside'])
        former_miss=set(foot['extra'])-set(foot['primary'])
        counts['triggered']+=int(name in rerun)
        counts['new_count']+=len(foot['details'])
        counts['empty']+=sum(not q['targets'] for q in foot['details'])
        counts['recovered']+=len(former_miss)
        counts['outside']+=foot['objects']-len(foot['inside'])
        counts['total']+=foot['objects']
        counts['miss']+=foot['objects']-len(foot['primary'])
        counts['added_px']+=len(info['extra'])
        counts['overlap_px']+=sum(q['overlap']for q in foot['details'])
        methods={k:(images[k][name],obs[k][name])for k in labels[:4]}
        if name in rerun:
            dec=review[name];note=rerun[name]
            assert dec['preferred']==note['preferred']
            counts['retained_secondary']+=int(note['preferred']=='direct')
            for kind in ('base','primary','direct'):
                decoded=dec['outputs'][kind];ref=note[kind]
                assert decoded['sha']==ref['sha'] and decoded['size']==ref['size']
                if kind!='direct':
                    anchor,targets=methods['L'if kind=='base'else 'Pair32']
                    assert anchor['sha']==decoded['sha'] and targets==decoded['objects']
                    assert all(float(anchor[f])==val for f,val in decoded['metrics'].items())
            test=dec['outputs']['direct']
            methods['direct']=(dict(test['metrics'],bytes=test['size'],sha=test['sha']),test['objects'])
            methods['selected']=methods['direct'if note['preferred']=='direct'else 'Pair32']
        else:methods['direct']=methods['selected']=methods['Pair32']
        for key,(row,targets)in methods.items():
            assert [(t['obj'],t['area'],t['hit'])for t in targets]==[(t['obj'],t['area'],t['hit'])for t in original]
            assert math.isclose(sum(t['area']*t['mse']for t in targets),float(row['target_sse']))
            if key!='A':assert int(row['bytes'])<=int(base['bytes'])
            facts.append(dict(name=name,method=key,trigger=int(name in rerun),sha=row['sha'],bytes=int(row['bytes']),
              target_px=foot['count'],target_sse=float(row['target_sse']),bg_sse=float(row['bg_sse']),added_objects=len(former_miss)))
            for t in targets:errors.append(dict(image=i,name=name,method=key,found=int(t['obj']in former_miss),**t))
    n=len(hints)
    assert n==664 and len(facts)==n*len(labels)
    def values(key,col):return v([r for r in facts if r['method']==key],col)
    subgroups={'all':lambda t:True,'hit':lambda t:t['hit'],'miss':lambda t:not t['hit'],
        'small':lambda t:t['area']<=16,'recovered':lambda t:t['found'],'uncovered':lambda t:not t['hit']and not t['found']}
    ix=np.random.default_rng(20261226).integers(0,n,size=(5000,n))
    def change(x,y):
        a=x[ix].sum(1);b=y[ix].sum(1)
        good=(a>0)&(b>0)
        return float(10*np.log10(x.sum()/y.sum())),*ci(10*np.log10(a[good]/b[good])),int(good.sum())
    summary=[];object_gain=[]
    for key in labels:
        series=[r for r in facts if r['method']==key]
        ref=[r for r in facts if r['method']=='Pair32']
        num=values(key,'target_px').sum()
        sse=values(key,'target_sse')
        b=values(key,'bytes').sum()
        diff=values('Pair32','target_sse')-sse
        gain,lo,hi,_=change(values('Pair32','target_sse'),sse)
        entry=dict(label=key,n=n,bytes=int(b),bpp=b*8/n/65536,target=ps(sse.sum(),num),
            bg=ps(values(key,'bg_sse').sum(),65536*n-num),gain=gain,lo=lo,hi=hi,
            rate=100*(b/values('Pair32','bytes').sum()-1),wins=int((diff>1e-6).sum()),loss=int((diff< -1e-6).sum()),
            changed=sum(a['sha']!=r['sha']for a,r in zip(series,ref)))
        summary.append(entry)
    for title,fn in subgroups.items():
        subset=[e for e in errors if fn(e)]
        if not subset:continue
        def cumulative(tag):
            x=[t for t in subset if t['method']==tag]
            ind=[t['image']for t in x]
            a=v(x,'area');m=v(x,'mse')
            return (len(x),int(a.sum()),np.bincount(ind,m,minlength=n),np.bincount(ind,m*a,minlength=n))
        k,p,u,z=cumulative('Pair32')
        for tag in labels:
            k0,p0,q,r=cumulative(tag);assert k0==k and p0==p
            g,lo,hi,valid=change(u,q);gain,lg,hg,_=change(z,r)
            object_gain.append(dict(subset=title,label=tag,num=k,images=int((u>0).sum()),area=p,
                instance=ps(q.sum(),k),delta=g,lo=lo,hi=hi,target=ps(r.sum(),p),target_delta=gain,
                target_lo=lg,target_hi=hg,valid=valid))
    data=dict(counts=dict(counts),summary=summary,groups=object_gain)
    final=folder/'rescue.json'
    if not check:final.write_text(json.dumps(data,indent=1,allow_nan=False))
    else:compare(data,readj(final),[])
    for stem,table in [('summary',summary),('groups',object_gain),('by_image',facts),('objects',errors)]:
        f=folder/(stem+'.csv')
        if not check:output(f,table)
        else:
            archived=read(f);assert len(archived)==len(table)
            for x,y in zip(archived,table):
                assert set(x)==set(y)
                for k in x:
                    if x[k]!=str(y[k]):compare(float(x[k]),y[k],[])
    print('verified',counts,len(facts),'image outcomes and',len(errors),'object outcomes')
    for r in summary[-2:]:print(r)
if __name__=='__main__':
    if '--train'in sys.argv:population('train')
    else:study('--verify'in sys.argv)
