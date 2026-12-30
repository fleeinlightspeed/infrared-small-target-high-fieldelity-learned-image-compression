"""Side-by-side effect of the Saturday primary trials and byte-only gate.

Recheck archived per-image PSNR against E01 and SA13. Prefer the exact baseline SSE.
Prior to SA13, reconstruct A from per-image PSNR and target area.
"""
from report import ROOT,save_csv,load,vector,compare,aligned
from older_check import tab,parsed
from pathlib import Path
import sys,numpy as np

def mean(rows,key):
    if key not in rows[0]:return None
    return float(np.mean([float(q[key]) for q in rows]))
def work(key):
    out=[];allrows={}
    sat=ROOT/'assets/saturday/tables';old=ROOT.parent/'codec'
    verifyfile=ROOT/'runs/SA13/side.csv'
    check={r['name']:r for r in tab(verifyfile)} if verifyfile.exists() else {}
    oldL={r["name"]:r for r in load("E01","test")[0]}
    for i in range(1,9):
        arm='SA01R' if i==1 else 'SA05R' if i==5 else f'SA{i:02d}';p=ROOT/'runs'/arm
        if not (p/'labels.csv').exists() or not (p/'status').exists() or int((p/'status').read_text()):continue
        rows=tab(p/'labels.csv');kind=rows[0]['method'];initial='L' if i<5 else 'A'
        table=old/('joint32' if i==1 else 'factor32') if i<5 else sat/('five664' if i==8 else 'simple664')
        oldrows={r['name']:r for r in tab(table/'by_image.csv')}
        a=[];b=[];c=[]
        assert len(rows)==len(oldrows)==(32 if i<5 else 664)
        for x in rows:
            name=x['name'];ref=oldrows[name]; area=int(x['pts'])
            base_size,baseline=parsed(ref,initial,area)
            assert int(x['base_bytes'])==base_size
            if i<5:
                t=oldL[name]
                assert base_size==t['size'] and x['base_sha']==t['sha'] and abs(t['sse']-baseline)<1e-6 and t['target']==area
                baseline=t['sse']
            elif check:
                t=check[name]
                assert base_size==int(t['bytes']) and x['base_sha']==t['sha'] and abs(float(t['target_sse'])-baseline)<1e-6
                assert int(t['target_px'])==area
                baseline=float(t['target_sse'])
            elif x['base_sha']==x['sha']:
                assert abs(float(x['sse'])-baseline)<1e-6
                baseline=float(x['sse'])
            v0=dict(name=name,sse=baseline,sha=x['base_sha'],size=base_size,target=area,predicted=0)
            v1=dict(v0,sse=float(x['sse']),sha=x['sha'],size=int(x['bytes']))
            a.append(v0);b.append(v1);c.append(v1 if v1['size']<=v0['size'] else v0)
        prior=['','SA01R','SA01R','SA02','','SA05R','SA06','SA07'][i-1]
        pair=allrows[prior][2] if prior else a
        if prior:
            aligned(pair,c);z=allrows[prior][0]
            assert [q['sha'] for q in z]==[q['sha'] for q in a]
        assert all(q['sse']==r['sse'] for q,r in zip(a,b) if q['sha']==r['sha'])
        allrows[arm]=(a,b,c)
        raw=compare(a,b);budget=compare(a,c);other=compare(pair,c)
        seconds=mean(rows,'search_s')
        t=dict(arm=arm,method=kind,base=initial,n=len(rows),matched=sum(x['match']=='True' for x in rows),
               raw=raw['delta'],raw_lo=raw['lo'],raw_hi=raw['hi'],over=sum(x['size']>y['size'] for x,y in zip(b,a)),
               gain=budget['delta'],gain_lo=budget['lo'],gain_hi=budget['hi'],parent=prior or initial,
               mean_search_s=seconds,rounds=mean(rows,'search_rounds'),measured=mean(rows,'measured'),
               trials=mean(rows,'tries'),net_edits=mean(rows,'net_edits'),selected_round=mean(rows,'selected_round'),
               action_s=mean(rows,'action_s'),encode_s=mean(rows,'encode_s'),optimization_s=mean(rows,'optimization_s'),
               packing_s=mean(rows,'packing_s'),**other)
        out.append(t)
        if key in (arm,'all'):print('{arm} {method} byte gate {gain:+.4f} [{gain_lo:+.4f},{gain_hi:+.4f}] {parent} diff {delta:+.4f} [{lo:+.4f},{hi:+.4f}], {win}/{tie}/{loss}'.format(**t),
            ('search {mean_search_s:.2f} s rounds {rounds:.2f} measured {measured:.2f} mean trials {trials:.1f}'.format(**t) if seconds else str({k:round(t[k],4) for k in ('action_s','encode_s','optimization_s','packing_s') if t[k] is not None})))
        if i==4:
            v=compare(allrows['SA03'][2],c)
            save_csv(ROOT/'pair32_vs_longZ.csv',[v])
            if key in (arm,'all'):print('pair32 vs long Z {delta:+.4f} [{lo:+.4f},{hi:+.4f}]'.format(**v))
    save_csv(ROOT/'saturday_comparisons.csv',out)
if __name__=='__main__':work(sys.argv[1])

