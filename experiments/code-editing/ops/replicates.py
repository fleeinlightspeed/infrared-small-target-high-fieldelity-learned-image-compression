"""Check every recorded hard index, scalar, entropy stream and reconstruction path."""
import sys,json,csv,numpy as np
from pathlib import Path
from analyze import output
root=Path(__file__).resolve().parents[1]
def compare(tag,ref='L100',img='001114'):
    names=['gao','naive','li02','li'];out=[]
    for k in names:
        src=root/'runs'/(ref+'_'+k)
        dst=root/'runs'/(tag+'_'+k)
        r0,r1=[json.loads((p/(img+'_z+0.json')).read_text())for p in (src,dst)]
        assert r0['device']==r1['device']=='cuda' and r0['seed']==r1['seed']
        assert len(r0['results'])==len(r1['results'])
        for a,b in zip(r0['results'],r1['results']):
            s=a['step'];assert b['step']==s
            name=img+f'_z+0_s{s}'
            x,y=[np.load(p/(name+'.npz'),allow_pickle=False)for p in (src,dst)]
            m,n=[(p/'packets'/(name+'.bin')).read_bytes()for p in (src,dst)]
            main=int(np.count_nonzero(x['q']!=y['q']))
            hyper=int(np.count_nonzero(x['r']!=y['r']))
            delta=float(y['dy']-x['dy'])
            out.append(dict(ref=ref,tag=tag,method=k,image=img,step=s,bytes_ref=len(m),bytes_rerun=len(n),exact=int(m==n),q_diff=main,r_diff=hyper,dy_diff=delta,score_ref=a['weight_score'],score_rerun=b['weight_score'],time_ref=a['time'],time_rerun=b['time']))
            if m==n:assert main==hyper==delta==0
    output(root/'checks'/(tag+'_compare.csv'),out)
    for method in names:
        rows=[x for x in out if x['method']==method]
        print(tag,method,'exact',sum(x['exact']for x in rows),'/',len(rows),'terminal q',rows[-1]['q_diff'],'r',rows[-1]['r_diff'],'dy',round(rows[-1]['dy_diff'],7),'seconds',round(rows[-1]['time_rerun'],2))
if __name__=='__main__':compare(*sys.argv[1:])
