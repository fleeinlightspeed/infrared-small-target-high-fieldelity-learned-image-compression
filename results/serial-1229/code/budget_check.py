from report import ROOT,read,save_csv
from check_orders import load
import sys
def compare(arm,ref="U08"):
    c,r,q=load(arm)
    x,y,w=load(ref)
    assert q[:len(w)]==w and len(q)==2*len(w)-1
    assert all(c[k]==x[k] for k in ['fit','hold','split','bank','batch','init_tensor_sha'])
    assert r[-1]['updates']==y[-1]['updates']==1036
    rows=[]
    for a,m,t in [(ref,x,y[-1]),(arm,c,r[-1]),(arm+'_half',c,r[len(w)-1])]:
        rows.append(dict(arm=a,epochs=t['epoch'],updates=t['updates'],sample_visits=t['samples'],
            group=m['group'],lr=m['lr'],passes=m['passes'],seconds=t['seconds'],initial=m['init_tensor_sha']))
    save_csv(ROOT/('budget_'+arm+'.csv'),rows)
    print('same initial parameters, same first 14 epochs (518 batches), 1036 updates, seconds',y[-1]['seconds'],r[-1]['seconds'])
if __name__=='__main__':compare(*sys.argv[1:])
