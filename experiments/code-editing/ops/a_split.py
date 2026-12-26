"""Recompute each method vs original A on fixed prefixes and the remaining images."""
from analyze import *
from confirm_values import compare
from extra import read
import vs_a
def from_disk(path):return json.loads(path.read_text())
def load_snapshots(path):
    status=from_disk(path/'stats.json')
    n=len(status['names'])
    assert n==664
    cfg,order,ref,dist=vs_a.check('originalA')
    assert order==status['names']
    methods={'A':[ref[k]for k in order]}
    if status['rows'][0]['label']=='A':
        archive=from_disk(path/'original_a.json')['rows']
        if 'A5_gao'in status['notes']:
            for i,k in enumerate(order):
                stem=k[:-4]
                packet=from_disk(run/'A5_gao/packets'/(stem+'_z+0.json'))
                assert len(packet['trial'])==1 and packet['trial'][0]['step']==5
                assert packet['config']['steps']==5 and packet['config']['method']=='gao'
                assert packet['config']['mask']=='pred'and packet['config']['save']=='5'
                if i<32:
                    older=from_disk(run/'A100_gao/packets'/(stem+'_z+0.json'))
                    assert older['trial'][1]['step']==5 and older['trial'][1]['sha']==packet['trial'][0]['sha']
    else:
        archive=from_disk(path/'versus_A.json')
    for r in status['rows']:
        key=r['label']
        if key=='A':continue
        if key=='L':tag=next(iter(status['notes']));kind='base'
        else:tag,kind=key.rsplit('_',1)
        m=load(str(path/'evaluated'/tag))[kind]
        assert len(m)==n
        methods[key]=[m[k]for k in order]
    assert list(methods)==[q['label']for q in archive]
    return methods,{r['label']:r for r in archive}

def same_a(table,verify=False):
    p=root/'tables'/table
    pool,archives=load_snapshots(p)
    rows=[]
    for name,sl in [('first32',slice(None,32)),('remaining',slice(32,None)),('all',slice(None))]:
        base=pool['A'][sl];n=len(base)
        ix=np.random.default_rng(20261226).integers(0,n,(5000,n))
        for tag,x in pool.items():
            one=x[sl]
            record=summarize(one,base,ix,tag)
            if name=='all':
                saved=archives[tag]
                compare(record,{k:saved[k]for k in record},[])
            for z in ('instance','small','miss'):
                a=v(base,z+'_mse_sum');b=v(one,z+'_mse_sum')
                if not a.sum():continue
                g=a[ix].sum(1);h=b[ix].sum(1)
                ok=(g>0)&(h>0)
                lo,hi=ci(10*np.log10(g[ok]/h[ok]))
                record.update({z+'_gain':float(10*np.log10(a.sum()/b.sum())),z+'_lo':lo,z+'_hi':hi,z+'_resamples':int(ok.sum())})
            rows.append(dict(scope=name,**record))
    result=p/'vs_a_splits.json'
    assert all(q.keys()==rows[0].keys() for q in rows)
    if verify:compare(from_disk(result),rows,[])
    else:
        result.write_text(json.dumps(rows,indent=1,allow_nan=False))
        output(p/'vs_a_splits.csv',rows)
    print(table,len(rows),'comparisons against A',n,'total test images')
if __name__=='__main__':
    for tag in sys.argv[1:]:same_a(tag)
