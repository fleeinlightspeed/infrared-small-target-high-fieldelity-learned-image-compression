"""Apply the same registered factorial contrasts to component-size subsets of the decoded files."""
import csv,json,numpy as np
from report import ROOT,read,load,aligned,save_csv,ratio
from confirm_effects import testid

def run():
    l,r=load('E01','test')
    frames=np.repeat(np.arange(len(l)),[len(x['objects']) for x in l])
    def col(v,key):return np.array([o[key] for row in v for o in row['objects']])
    area=col(l,'area');assert len(area)==945
    allarms=['W04','W07','W06','W01','E04','E02','E03','E00']
    arr=[col(l,'sse')]
    for x in allarms:
        ll,rr=load(testid(x),'test');aligned(ll,l,True)
        assert np.array_equal(area,col(rr,'area'))
        arr.append(col(rr,'sse'))
    draws=np.random.default_rng(1229).integers(0,len(l),(10000,len(l)),dtype=np.int32)
    counts=np.vstack([np.ones(len(l))]+[np.bincount(a,minlength=len(l)) for a in draws])
    def w(item):
        return np.array([item.get(x,0) for x in allarms])
    groups={r['contrast']:w(json.loads(r['weights'])) for r in csv.DictReader((ROOT/'factor_spatial.csv').open(encoding='utf-8-sig'))}
    for i in range(4):
        groups['point_'+allarms[i+4]]=w({allarms[i+4]:1,allarms[i]:-1})
    groups['actor_E00']=w(dict(E00=1,E02=-1))
    groups['delta_E00']=w(dict(E00=1,E03=-1))
    estimates={};rows=[]
    def add(name,which,z):
        a,b=np.quantile(z[1:],[.025,.975])
        rows.append(dict(effect=name,subset=which,mean=z[0],lo=a,hi=b))
    for name,c in [('small',area<=16),('large',area>16),('all',area>0)]:
        v=np.stack([np.bincount(frames[c],weights=x[c],minlength=len(l)) for x in arr])
        t=counts@v.T
        g=ratio(t[:,[0]],t[:,1:])
        for key,coefs in groups.items():
            z=g@coefs;add(key,name,z);estimates[key,name]=z
    for key in groups:
        add(key,'small_minus_large',estimates[key,'small']-estimates[key,'large'])
    for row in csv.DictReader((ROOT/'factor_spatial_test.csv').open(encoding='utf-8-sig')):
        assert abs(float(row['value'])-estimates[row['name'],'all'][0])<1.e-8
    save_csv(ROOT/'risk/size_factorial.csv',rows)
    for r in rows:
        if r['effect'] in ('point','actor','delta','point_E00','actor_E00','delta_E00') and r['subset']!='all':
            print('{effect} {subset} {mean:+.3f} [{lo:+.3f},{hi:+.3f}]'.format(**r))
if __name__=='__main__':run()
