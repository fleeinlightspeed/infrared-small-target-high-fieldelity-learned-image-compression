"""Historical prefix-head diagnostic. Compares caps within policies for context.
Only comparisons at the same cap directly isolate addition of the learned head.
"""
from roi_archived import load_one, out
from report import vector,ratio,aligned,compare,save_csv
import numpy as np
def run():
    tab={}
    for key in ('state','round','offline'):tab.update(load_one(key))
    stats=[]
    for tag,ref in [('AP','A'),('P','R')]:
        for n in (1,4,8,16,32):
            h=tab[f'{tag}_{n}']
            for t in (1,4,8,16,32):
                b=tab[f'{ref}_{t}']
                joint=compare(b,h)
                same=0;eq=0
                for i,j in zip(h,b):
                    x,y=i['action_list'],j['action_list']
                    k=min(len(x),len(y));same+=x[:k]==y[:k]
                    if x==y:
                        eq+=1
                        assert i['trial_sha']==j['trial_sha']
                if n==t:assert same==64
                stats.append(dict(head=tag,ref=ref,head_cap=n,base_cap=t,
                  mean_try_head=vector(h,'attempted').mean(),mean_try_base=vector(b,'attempted').mean(),
                  matched_prefix=same,same_length_and_path=eq,**joint))
                if n==32 and t in (4,8,16,32):print(tag,n,ref,t,'common',same,('Δ {delta:+.3f} [{lo:+.3f}, {hi:+.3f}]').format(**joint))
    save_csv(out/'stop_budgets.csv',stats)
    rng=np.random.default_rng(1229)
    idx=rng.integers(0,64,(10000,64))
    def gaps(f):
        p,a,r,b=[vector(tab[k+'_32'],f) for k in ('P','AP','R','A')]
        def calc(x):return ratio((r[x].sum(-1)*a[x].sum(-1)),(p[x].sum(-1)*b[x].sum(-1)))
        return calc(np.arange(64)),*np.quantile(calc(idx),[.025,.975])
    ans=[]
    for f in ['sse','trial_sse']:
        d,l,u=gaps(f);ans.append(dict(field=f,interaction=d,lo=l,hi=u))
        print(f,round(d,4),round(l,4),round(u,4))
    save_csv(out/'stop_interaction.csv',ans)
if __name__=='__main__':run()
