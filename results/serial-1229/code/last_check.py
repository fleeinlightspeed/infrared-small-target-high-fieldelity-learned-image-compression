from report import read,load,aligned,ROOT
from factors import contrast
import json,sys
def check(k,z):
    l,r=load(k,'hold')
    b,t=load(z,'hold')
    aligned(l,b,True)
    assert read(ROOT/'runs'/k/'condition.json')['checkpoint']=='last_proposal'
    for a,c in zip(r,t):
        for field in ('passes','decisions','planned','reconstructions'):
            assert a[field]==c[field], (field,a['name'])
    print('verified stages, decisions, planned moves and reconstructions for',len(t),'images against',z)
    print('last differs from historical count',sum(a['attempted']!=c['attempted'] for a,c in zip(r,t)))
if __name__=='__main__':
    check(*sys.argv[1:])
    if sys.argv[1]=='O14':
        r=contrast({'O03':1,'O02':-1,'O14':-1,'O13':1})
        print('midpoint × history',r)
        (ROOT/'last_interaction.json').write_text(json.dumps(r,indent=1))
