"""Verify that reported terminal-only comparisons used matching paths up to the last choice."""
from report import load,aligned,save_csv,ROOT
import sys
def check(k,z):
    l,x=load(k,'hold');b,y=load(z,'hold')
    aligned(l,b,True)
    rows=[]
    for a,c in zip(x,y):
        diff=[f for f in ('passes','decisions','planned') if a.get(f)!=c.get(f)]
        rows.append(dict(arm=k,reference=z,name=a['name'],pass_diff=','.join(diff),equal_attempt=a.get('attempted')==c.get('attempted'),
            same=a['sha']==c['sha'],diff_sse=a['sse']-c['sse'],synthesis=a['reconstructions'],ref_synthesis=c['reconstructions']))
    save_csv(ROOT/f'path_{k}_{z}.csv',rows)
    print(k,z,'counts differ',sum(bool(a['pass_diff']) for a in rows),'attempts differ',
          sum(not a['equal_attempt'] for a in rows),'same files',sum(a['same'] for a in rows))
if __name__=='__main__':check(*sys.argv[1:])
