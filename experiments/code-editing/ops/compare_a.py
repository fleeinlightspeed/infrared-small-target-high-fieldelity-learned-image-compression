"""Full stream and pixel-error identity against the original A control.

Reconstruct fixed-stop and single-trial-guard summaries without looking at any
reference error when choosing the packet. Requires stored decoded checkpoints.
"""
from analyze import *
from extra import read
from confirm_values import compare
import vs_a
def data(p):return json.loads(p.read_text())
def verify(table,check=False):
    base_dir=root/'tables'/table
    stat=data(base_dir/'stats.json')
    methods=list(stat['notes']);names=stat['names'];n=len(names)
    assert stat['rows'][0]['label']=='A' and n in (1,2,4,8,16,32,64,128,256,664)
    _,seq,rows,original_dist=vs_a.check('originalA')
    assert names==seq[:n]
    ix=np.random.default_rng(20261226).integers(0,n,(5000,n))
    origin=[rows[name]for name in names]
    def summarize_against_a(label,items):
        summary=summarize(items,origin,ix,label)
        m0,m=[v(src,'instance_mse_sum')for src in (origin,items)]
        low,high=ci(10*np.log10(m0[ix].sum(1)/m[ix].sum(1)))
        return dict(**summary,inst_gain=10*np.log10(m0.sum()/m.sum()),inst_lo=low,inst_hi=high)
    raw_list=[summarize_against_a('A',origin)]
    trace=base_dir/'trajectory.csv';stops=[]
    tmp={(r['tag'],r['name'],int(r['step'])):r for r in read(trace)}if trace.exists()else {}
    available=0
    for tag in methods:
        packets=run/tag/'packets'
        files=base_dir/'evaluated'/tag
        actual=load(str(files))
        for name in names:
            orig=rows[name];q=actual['base'][name]
            assert q['sha']==orig['sha'] and q['arch']=='A'
            assert (packets/(name[:-4]+'_base.bin')).read_bytes()==(run/'originalA/packets'/(name[:-4]+'.bin')).read_bytes()
            for item in ('target_sse','target_px','bg_sse','bytes','object_count','instance_mse_sum','small_count','small_mse_sum','miss_count','miss_mse_sum'):
                assert orig[item]==q[item],(name,item,orig[item],q[item])
        for r in read(files/'dists.csv'):
            if r['kind']=='base':assert float(r['dists'])==original_dist[r['name']]
        for kind in ('raw','cap'):
            raw_list.append(summarize_against_a(tag+'_'+kind,[actual[kind][k]for k in names]))
        metas=[data(packets/(name[:-4]+'_z+0.json'))for name in names]
        if not tag.startswith('A100_'):continue
        assert all(r['config']['arch']=='A' and r['config']['steps']==100 and r['config']['mask']=='pred' for r in metas)
        assert all([z['step']for z in r['trial']]==[1,5,10,25,50,75,100]for r in metas)
        for i,step in enumerate([1,5,10,25,50,75,100]):
            pairs=[];single=[]
            for j,meta in enumerate(metas):
                base=meta['base'];cand=meta['trial'][i]
                key=tag,names[j],step
                assert key in tmp and tmp[key]['sha']==cand['sha']
                tr=tmp[key]
                assert int(tr['bytes'])==cand['size'] and int(tr['target_px'])==origin[j]['target_px']
                row={k:(float(t) if k in origin[j] and isinstance(origin[j][k],float) else t)for k,t in tr.items()}
                accepted=cand['size']<=base['size'] and cand['all_sse']<=base['all_sse']*1.01 and (cand['score'],cand['size'])<(base['score'],base['size'])
                pairs.append(row);single.append(row if accepted else origin[j])
                available+=1
            stops.extend([summarize_against_a(tag+'@'+str(step)+suffix,items)for suffix,items in [('_raw',pairs),('_single',single)]])
    assert len(raw_list)==len(stat['rows'])
    for u,z in zip(raw_list,stat['rows']):
        compare({k:u[k]for k in z},z,[])
    payload=dict(n=n,methods=methods,reference='originalA',checks=n*len(methods),rows=raw_list,stops=stops,trajectories=available)
    dst=base_dir/'original_a.json'
    if check:
        compare(data(dst),payload,[])
    else:
        dst.write_text(json.dumps(payload,indent=1,allow_nan=False))
        output(base_dir/'original_a.csv',raw_list)
        if stops:output(base_dir/'single_trial.csv',stops)
    print(table,payload['checks'],'original A packets and decoded metrics identical',available,'fixed-stop candidates checked')
if __name__=='__main__':verify(sys.argv[1],'--check'in sys.argv)
