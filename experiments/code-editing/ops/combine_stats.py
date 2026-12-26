"""Join already frozen selections with decoded metrics by image and SHA256."""
import hashlib,json,sys
from collections import Counter
import numpy as np
from analyze import root,v,ps,ci,output
from extra import read
import combine
from confirm_values import compare
def stats(table,check=False):
    d=root/'tables'/table
    f=d/'choices.json'
    plan=json.loads(f.read_text())
    n=plan['n']
    assert table=='combine'+str(n) and plan==combine.calculate(n)
    selections=plan['decisions']
    names=[r['name']for r in selections['L']]
    snapshots=('paired32','factor32')if n==32 else ('main664','joint664')
    bysha={};refs={}
    fields='bytes target_px target_sse object_count instance_mse_sum bg_sse small_count small_mse_sum miss_count miss_mse_sum'.split()
    for name in snapshots:
        folder=root/'tables'/name
        assert json.loads((folder/'stats.json').read_text())['names']==names
        for path in (folder/'evaluated').glob('*/results.csv'):
            tag=path.parent.name
            if tag not in combine.sources:continue
            for x in read(path):
                key=(x['name'],x['sha'])
                data={k:float(x[k])for k in fields}
                assert bysha.setdefault(key,data)==data
                if x['kind']=='raw'and tag in combine.integer:refs[tag,x['name']]=x['sha']
    frames={};records=[]
    for label,stream in selections.items():
        assert [r['name']for r in stream]==names
        frames[label]=[]
        for item in stream:
            name=item['name'];key=(name,item['sha'])
            values=bysha[key]
            assert item['size']==values['bytes']
            if label in combine.integer:assert refs[label,name]==item['sha']
            row=dict(label=label,name=name,sha=item['sha'],source=item['source'],step=item['step'],score=item['score'],**values)
            frames[label].append(row);records.append(row)
    groups=[('first32',0,32)]+([('remaining',32,n),('all',0,n)]if n>32 else [])
    summary=[];paired=[]
    for scope,i,j in groups:
        count=j-i
        ix=np.random.default_rng(20261226).integers(0,count,(5000,count))
        for label,mo in frames.items():
            rows=mo[i:j]
            def tot(k):return v(rows,k).sum()
            def method_amount(tags):return sum(r['source']in tags for r in rows)
            new=dict(scope=scope,label=label,n=count,bytes=int(tot('bytes')),bpp=8*tot('bytes')/(count*65536),
                target=ps(tot('target_sse'),tot('target_px')),instance=ps(tot('instance_mse_sum'),tot('object_count')),
                small=ps(tot('small_mse_sum'),tot('small_count')),miss=ps(tot('miss_mse_sum'),tot('miss_count')),
                bg=ps(tot('bg_sse'),count*65536-tot('target_px')),papers=method_amount(combine.paper))
            new.update({'from_'+k:method_amount([k])for k in ('base',*combine.sources)})
            summary.append(new)
            for ref in ['L','TPair32','integers']:
                baseline=frames[ref][i:j]
                def diff(k):return v(baseline,k)-v(rows,k)
                estimate=dict(scope=scope,ref=ref,label=label,n=count,
                    changed=sum(r['sha']!=b['sha']for r,b in zip(rows,baseline)),
                    wins=int((diff('target_sse')>1e-6).sum()),loss=int((diff('target_sse')< -1e-6).sum()))
                for key,value in [('target','target_sse'),('instance','instance_mse_sum'),('rate','bytes'),('bg','bg_sse'),('prediction','score')]:
                    a=v(baseline,value);b=v(rows,value)
                    fn=(lambda x,y:100*(y/x-1))if key=='rate'else(lambda x,y:10*np.log10(x/y))
                    estimate[key]=float(fn(a.sum(),b.sum()))
                    estimate[key+'_lo'],estimate[key+'_hi']=ci(fn(a[ix].sum(1),b[ix].sum(1)))
                paired.append(estimate)
    result=dict(n=n,sha=hashlib.sha256(f.read_bytes()).hexdigest(),summary=summary,paired=paired)
    final=d/'combination.json'
    if check:
        compare(result,json.loads(final.read_text()),[])
        for file,col in [('summary',summary),('paired',paired),('by_image',records)]:
            old=read(d/(file+'.csv'))
            assert len(old)==len(col)
            for x,y in zip(old,col):
                assert set(x)==set(y)
                for k in x:
                    if x[k]!=str(y[k]) and not(y[k]is None and x[k]==''):compare(float(x[k]),y[k],[])
    else:
        final.write_text(json.dumps(result,indent=1,allow_nan=False))
        output(d/'summary.csv',summary);output(d/'paired.csv',paired);output(d/'by_image.csv',records)
        for r in paired:
            if r['ref']=='TPair32' and r['scope']==groups[-1][0]:
                print(r['label'],r['changed'],'changed','%+.3f [%+.3f,%+.3f]dB'%(r['target'],r['target_lo'],r['target_hi']))
    print(table,len(records),'selections checked against previously decoded hashes',len(paired),'estimates')
if __name__=='__main__':stats(sys.argv[1],'--verify' in sys.argv[2:])
