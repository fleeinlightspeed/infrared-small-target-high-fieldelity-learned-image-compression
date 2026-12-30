"""Recalculate comparable strict per-image A budgets for the 18 archived alternatives."""
from report import ROOT,save_csv,compare,aligned
from older_check import tab,parsed
from side_check import parse
from collections import defaultdict
def work():
    src=ROOT/'assets/saturday/tables'
    data=defaultdict(list)
    for r in parse(ROOT.parent/'phase664/details.csv'):
        data[r['label']].append(r)
    a=data['A'];assert len(a)==664
    diagnostics=[]
    for sub,names in [('simple664',['Aone_Sharp','Aone_Feed','Aone_Unit']),('five664',['A5_gao'])]:
        old=tab(src/sub/'by_image.csv');assert len(old)==len(a)
        decoded=tab(src/sub/'decoded.csv');cand=tab(src/sub/'candidates.csv')
        d={(r['label'],r['name']):r for r in decoded}
        c={(r['tag'],r['name']):r for r in cand}
        assert len(d)==len(decoded)==664*(1+2*len(names))
        assert len(c)==len(cand)==664*len(names)
        for q in decoded:
            assert sum(int(q[k]) for k in ['head','side','step_info','zbytes','ybytes'])==int(q['byte_count'])
        caps=defaultdict(list)
        for t,r in zip(old,a):
            n=int(float(t['n_target_px']))
            b,v=parsed(t,'A',n)
            assert r['name']==t['name'] and r['target']==n and r['size']==b and abs(v-r['sse'])<1e-7
            assert float(d['A',r['name']]['sse'])==r['sse']
            for method in names:
                b,z=parsed(t,method+'_raw',n)
                key=r['name'];q=d[method+'_raw',key];g=d[method+'_cap',key];f=c[method,key]
                assert q['magic']==('CEL1' if method=='A5_gao' else 'FLX1')
                assert b==int(q['byte_count'])==int(f['bytes']) and abs(z-float(q['sse']))<1e-7
                z=float(q['sse'])
                assert (int(f['size_ok'])==1)==(b<=r['size']) and f['raw']=='1'
                assert int(f['cap'])==int(all(f[field]=='1' for field in ['size_ok','error_ok','pred_better']))
                chosen=q if f['cap']=='1' else d['A',key]
                for field in ['sse','magic','byte_count','tgt','name','background']:assert g[field]==chosen[field],(key,method,field)
                caps[method].append(dict(r,sse=float(g['sse']),size=int(g['byte_count'])))
                # No historical hash in these tables. Do not infer packet identity from SSE.
                data[method].append(dict(name=r['name'],target=n,predicted=0,size=b,sse=z,sha=None))
        for method in names:
            gr=[t for t in cand if t['tag']==method];q=[t for t in decoded if t['label']==method+'_raw']
            avg=lambda k:sum(float(t[k]) for t in q)/len(q)
            history=compare(a,caps[method])
            diagnostics.append(dict(tag=method,n=len(gr),magic=q[0]['magic'],historical=history['delta'],raw_steps=sum(int(t['step_info']) for t in q),
                   fits=sum(t['size_ok']=='1' for t in gr),passes=sum(t['cap']=='1' for t in gr),
                   old_opt_s=avg('t_opt'),old_check_s=avg('t_verify')))
    save_csv(ROOT/'a_syntax.csv',diagnostics)
    for tag in ['Three','Block','Center','Fold','Guided']:
        assert all(t['size']==u['size'] for t,u in zip(data[tag],data['Three']))
    for tag in ['Aligned','AlignedNet','BudgetBlock','BudgetCenter','BudgetFold']:
        assert all(t['size']==u['size'] for t,u in zip(data[tag],data['Aligned']))
    use={tag:[u if u['size']<=r['size'] else r for r,u in zip(a,group)] for tag,group in data.items()}
    stats=[]
    for tag,current in data.items():
        aligned(a,current)
        after=use[tag]
        raw=compare(a,current);gate=compare(a,after)
        stats.append(dict(method=tag,images=len(current),raw=raw['delta'],raw_lo=raw['lo'],raw_hi=raw['hi'],
            raw_total=sum(t['size'] for t in current),over=sum(t['size']>r['size'] for t,r in zip(current,a)),
            gain=gate['delta'],lo=gate['lo'],hi=gate['hi'],win=gate['win'],tie=gate['tie'],loss=gate['loss'],
            total=sum(t['size'] for t in after)))
        if tag.startswith('A'):
            print(tag,'gain {gain:+.4f} [{lo:+.4f}, {hi:+.4f}], {win}/{tie}/{loss}'.format(**stats[-1]))
    save_csv(ROOT/'a_gate.csv',stats)
    checks=[]
    for base,tag in [('Aone_Feed','Aone_Unit'),('Aone_Unit','A5_gao'),('Aone_Unit','BudgetBlock'),
                     ('Aligned','BudgetBlock'),('Aligned','AlignedNet'),('BudgetCenter','BudgetFold')]:
        z=compare(use[base],use[tag]);z.pop('identical')
        checks.append(dict(base=base,method=tag,**z))
        print(base,'to',tag,'{delta:+.4f} [{lo:+.4f},{hi:+.4f}] {win}/{tie}/{loss}'.format(**z))
    save_csv(ROOT/'a_gate_pairs.csv',checks)
if __name__=='__main__':work()

