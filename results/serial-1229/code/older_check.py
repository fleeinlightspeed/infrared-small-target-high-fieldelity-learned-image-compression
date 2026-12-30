"""Recover historical raw versus cap and enforce the identical, trial-independent file limit."""
import csv,sys,math
import numpy as np
from report import ROOT,save_csv,ratio
from collections import defaultdict
def tab(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def parsed(row,tag,n):
    psnr=float(row[tag+'_psnr'])
    return int(row[tag+'_bytes']),65025*n*10**(-psnr/10.)
def check(tag,source,ref,now=None):
    totals=[]
    if now:
        d={r['name']:r for r in now}
        assert len(d)==len(source)==len(now)
    for r in source:
        name=r['name']
        pts=int(float(r['n_target_px']))
        b,s=parsed(r,ref,pts);raw,x=parsed(r,tag+'_raw',pts);cap,y=parsed(r,tag+'_cap',pts)
        if now:
            z=d[name]
            assert int(z['pts'])==pts and int(z['base_bytes'])==b
            if z['match']=='True':
                assert int(z['bytes'])==raw and abs(float(z['sse'])-x)<1e-6
            x=float(z['sse']);raw=int(z['bytes'])
        totals.append([b,s,raw,x,cap,y,int(raw>b),min(raw,b),x if raw<=b else s])
    v=np.array(totals)
    b,s,r,x,c,y,over,u,t=v.sum(0)
    out=dict(method=tag,n=len(source),ref=ref,bytes_base=int(b),raw_total=int(r),raw_gain=ratio(s,x),
        historical_cap_total=int(c),historical_cap_gain=ratio(s,y),oversize=int(over),byte_gate_total=int(u),byte_gate_gain=ratio(s,t),
        byte_gate_worse=int((v[:,8]-v[:,1]>1e-6).sum()))
    return out
def main(key):
    files=ROOT/'assets/saturday/tables'
    methods={'Aone_'+q:('A',files/'simple664/by_image.csv') for q in ['Sharp','Feed','Unit']}
    methods.update(A5_gao=('A',files/'five664/by_image.csv'))
    paths=ROOT.parent/'codec'
    for tag in ('TPair16','TPair32','TControl18','TLongZ'):
        methods[tag]=('L',paths/('joint32' if tag=='TControl18' else 'factor32')/'by_image.csv')
    archive=[]
    for k,(name,path) in methods.items():
        t=check(k,tab(path),name)
        archive.append(t)
        if key=='archive':
            print(k,'raw {raw_gain:+.3f} over {oversize} bytes only {byte_gate_gain:+.3f} original cap {historical_cap_gain:+.3f}'.format(**t))
    save_csv(ROOT/'old_raw_cap.csv',archive)
    replays=[]
    for f in sorted((ROOT/'runs').glob('*/labels.csv')):
        if not f.parent.name.startswith('SA'):continue
        from packet_audit import inspect
        inspect(f)
        rows=tab(f)
        arm=f.parent.name
        k=rows[0]['method'];name,path=methods[k]
        t=check(k,tab(path),name,rows)
        q=dict(arm=arm,matched=sum(r['match']=='True' for r in rows),**t)
        replays.append(q)
        if arm==key:print(arm,k,'matched {matched}/{n} raw {raw_gain:+.4f} over {oversize} byte gate {byte_gate_gain:+.4f}'.format(**q))
    save_csv(ROOT/'saturday_real.csv',replays)
if __name__=='__main__':main(sys.argv[1])
