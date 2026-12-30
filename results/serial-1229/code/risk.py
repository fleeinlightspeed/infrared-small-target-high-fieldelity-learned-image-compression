"""Frame-level risk and concentration. No choice uses the outputs of this script."""
from report import ROOT,load,vector,read,save_csv,ratio
import numpy as np,sys
def make(k,s):
    l,r=load(k,s)
    a,b=vector(l),vector(r)
    ok=(a*b)>0
    per=ratio(a[ok],b[ok])
    idx=np.argsort(a-b)
    all_orig=vector(l,'bg')+a
    all_out=vector(r,'bg')+b
    by_image=[dict(name=l[i]['name'],target=l[i]['target'],L_SSE=a[i],new_SSE=b[i],difference=a[i]-b[i],
                    dB=ratio(a[i],b[i]) if ok[i] else None,edits=r[i]['edits'],reason=r[i].get('reason',''),
                    L_bytes=l[i]['size'],bytes=r[i]['size']) for i in idx]
    if k.startswith(('E','C')) or k in ['T01','T05','T06','U08','U18','U19','U15','M03','M06']:
        folder=ROOT/'risk'
        folder.mkdir(exist_ok=True)
        save_csv(folder/(k+'.csv'),by_image)
    cut=np.argsort(a,kind='stable')[3*len(a)//4:]
    x=(a-b)
    return dict(arm=k,split=s,n=len(a),pooled_gain=ratio(a.sum(),b.sum()),mean_image=per.mean(),
                low_p10=np.quantile(per,.10),median=np.median(per),p90=np.quantile(per,.9),
                win=int((b<a).sum()),same=int((a==b).sum()),lose=int((b>a).sum()),
                down1=int((per<=-1).sum()),up1=int((per>=1).sum()),worst=float(min(per)),
                high_L_sse_gain=ratio(a[cut].sum(),b[cut].sum()),high_L_sse_saved=x[cut].sum(),
                low_L_sse_saved=x.sum()-x[cut].sum(),sum_saved=x.sum(),global_up_over_1pct=int((all_out>1.01*all_orig).sum()),
                num_nonzero=int(ok.sum()))
if __name__=='__main__':
    out=[]
    for p in sorted((ROOT/'runs').glob('*/*/verified.json')):
        m=read(p)['metrics'];k=m['arm'];r=make(k,m['split'])
        assert abs(r['pooled_gain']-m['gain'])<1e-8
        out.append(r)
        if k in sys.argv[1:]:print(k,'by image {mean_image:+.3f} median {median:+.3f} p10 {low_p10:+.3f} down1 {down1} high-L gain {high_L_sse_gain:+.3f}'.format(**r))
    save_csv(ROOT/'risk.csv',out)

