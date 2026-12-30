"""32-image historical search controls and zero-reconstruction references.
Reported search cost is Joint construction and solve, excluding export and verification.
"""
from report import ROOT,save_csv,read,load,aligned,compare
from older_check import tab
import numpy as np
import sys
def avg(vals):return float(np.mean(vals))
def work(limit=4):
    raw={};stats=[];seq={};names=[]
    baseline,current=load('E01','test')
    for i in range(1,limit+1):
        arm='SA01R' if i==1 else f'SA{i:02d}'
        dst=ROOT/'runs'/arm
        rows=tab(dst/'labels.csv')
        assert int((dst/'status').read_text())==0
        family=rows[0]['method']
        assert len(rows)==32
        if i==1:names=[r['name'] for r in rows]
        assert [r['name'] for r in rows]==names==[r['name'] for r in baseline[:32]]
        records=[];traces=[];seconds=[];tested=[];motions=[];pairs=[];selected=[];trials=[];measured=[];calls=[]
        for j,(r,a) in enumerate(zip(rows,baseline[:32])):
            packet=read(dst/'packets'/f'{j:04d}.json')
            tr=packet['trace'];traj=tr['trajectory'];traces.append(traj)
            trial,=packet['trial'];base=packet['base']
            assert a['name']==r['name']==packet['name']
            assert a['sha']==base['sha']==r['base_sha']
            assert r['sha']==trial['sha'] and trial['size']==int(r['bytes'])<=a['size']
            assert trial['all_sse']<=1.01*base['all_sse'] and trial['score']<=base['score']
            assert tr['tries']<=12
            assert len(traj)==int(r['search_rounds']) and tr['measured']==int(r['measured'])==1+sum(1+q['searched'] for q in traj)
            if i==4: assert seq['SA02'][j]==traj[:len(seq['SA02'][j])]
            cfg=packet['config']
            assert cfg['steps']==(16 if i<=2 else 32)
            assert all(q['searched']==cfg['target']+cfg['saving']+cfg['paired'] for q in traj)
            # One initial batch, a gradient and a direct/saving batch every round.
            # Joint.combine issues a separate synthesis batch for paired candidates.
            calls.append(1+len(traj)*(2+int(cfg['paired']>0)))
            tested.append(sum(q['searched'] for q in traj))
            pairs.append(sum(q['joint'] for q in traj))
            motions.append(sum(q['pick']>=0 for q in traj))
            selected.append(tr['step']);trials.append(tr['tries']);measured.append(tr['measured'])
            seconds.append(float(r['search_s']))
            records.append(dict(a,sse=float(r['sse']),size=trial['size'],sha=trial['sha']))
        raw[arm]=records;seq[arm]=traces
        c=compare(baseline[:32],records)
        rr=[len(q) for q in traces]
        stats.append(dict(arm=arm,method=family,avg_s=avg(seconds),median_s=float(np.median(seconds)),p90_s=float(np.quantile(seconds,.9)),
            rounds=avg(rr),moves=avg(motions),pair_moves=avg(pairs),pairs_in_a_search=sum(n>0 for n in pairs),
            candidates=avg(tested),synthesis_batches=avg(calls),solver_ms_per_round=1000*sum(seconds)/sum(rr),synthesized_items=avg(measured),packed_changes=avg(trials),selected=avg(selected),
            net_edits=avg([int(r['net_edits']) for r in rows]),selected_before_last=sum(k<t for k,t in zip(selected,rr)),
            same_trace=sum(x['trace_match']=='True' for x in rows),prefix=sum(int(x['matched_prefix']) for x in rows),rounds_sum=sum(rr),
            same_packet=sum(x['match']=='True' for x in rows),**c))
    if limit==4:
        for arm,label in [('E01','R4'),('CI06','2x16 no Delta')]:
            match,records=load(arm,'test');records=records[:32]
            aligned(baseline[:32],match[:32],True)
            c=compare(baseline[:32],records)
            s=[r['seconds'] for r in records]
            stats.append(dict(arm=arm,method=label,avg_s=avg(s),median_s=float(np.median(s)),p90_s=float(np.quantile(s,.9)),
                rounds=avg([r['passes'] for r in records]),moves=avg([r['decisions'] for r in records]),
                synthesis_batches=avg([r['reconstructions'] for r in records]),synthesized_items=avg([r['reconstructions'] for r in records]),net_edits=avg([r['edits'] for r in records]),**c))
    save_csv(ROOT/'saturday_search32.csv',stats)
    for s in stats:
        print('{arm} {delta:+.3f} mean {avg_s:.2f}s med {median_s:.2f}s p90 {p90_s:.2f}s edits {net_edits:.2f}'.format(**s),
                ('trace {same_trace}/32 prefix {prefix}/{rounds_sum}, choose earlier {selected_before_last}'.format(**s) if s['arm'].startswith('SA') else ''))
if __name__=='__main__':work(int(sys.argv[1]) if len(sys.argv)>1 else 4)

