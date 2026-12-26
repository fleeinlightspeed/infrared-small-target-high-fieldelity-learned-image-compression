"""Check the allocation with no labels, then join held-out evaluation by image and SHA."""
from analyze import *
from extra import read
import batch_select
import argparse
def study(tab,reference,write=True):
    base_dir=root/'tables'/tab
    def j(path):return json.loads(path.read_text())
    a=j(base_dir/'allocations.json')
    assert a==batch_select.choose(a['arch'],a['tags'],a['n'])
    n=a['n'];order=a['decisions']
    records=read(base_dir/'decoded.csv')
    details=read(base_dir/'object_scores.csv')
    scores={(d['name'],d['sha']):d for d in records}
    assert len(scores)==len(records)
    objects={}
    for p in details:objects.setdefault((p['name'],p['sha']),[]).append(p)
    assert scores.keys()==objects.keys()=={(d['name'],d['sha'])for ds in order.values()for d in ds}
    for key,row in scores.items():
        obj=objects[key]
        assert int(row['object_count'])==len(obj)
        assert int(row['target_px'])==sum(int(r['area'])for r in obj)
        assert math.isclose(float(row['target_sse']),sum(int(r['area'])*float(r['mse'])for r in obj))
        assert math.isclose(float(row['instance_mse_sum']),sum(float(r['mse'])for r in obj))
    ordered={k:[{**scores[(d['name'],d['sha'])],**d,'bytes':d['size']}for d in ds]for k,ds in order.items()}
    for t in a['tags']:
        chosen=j(root/'tables'/reference/'evaluated'/t/'chosen.json')
        for r in ordered['Zlocal'if t=='Zlocal'else t+'_frame']:
            assert chosen[r['name']]['raw'if t=='Zlocal'else 'cap']['sha']==r['sha']
    stats=[];selected=[]
    pairs=ordered['base']
    for k,values in ordered.items():
        other=ordered[k[:-6]+'_frame']if k.endswith('_batch')else pairs
        sse=v(values,'target_sse').sum();bg=v(values,'bg_sse').sum();total=int(v(values,'bytes').sum())
        assert total<=a['max_bytes'] and all(x['all_sse']<=1.01*y['all_sse']for x,y in zip(values,pairs))
        assert all(x['name']==y['name']and x['target_px']==y['target_px']for x,y in zip(values,pairs))
        by_source=Counter(r['source']for r in values)
        def difference(field,ctrl):return 10*math.log10(v(ctrl,field).sum()/v(values,field).sum())
        different=[x['sha']!=y['sha']for x,y in zip(values,other)]
        stats.append(dict(method=k,n=n,bytes=total,bpp=total*8/(n*65536),
                  rate_pct=100*(total/a['max_bytes']-1),slack=a['max_bytes']-total,
                  target=ps(sse,v(values,'target_px').sum()),target_gain=difference('target_sse',pairs),
                  instance=ps(v(values,'instance_mse_sum').sum(),v(values,'object_count').sum()),
                  instance_gain=difference('instance_mse_sum',pairs),bg=ps(bg,65536*n-v(values,'target_px').sum()),
                  bg_gain=difference('bg_sse',pairs),proxy_gain=difference('score',pairs),
                  mean_dists=float(v(values,'dists').mean()),changed=sum(different),
                  over=int((v(values,'bytes')>v(pairs,'bytes')).sum()),extra=int((v(values,'bytes')-v(pairs,'bytes')).max()),
                  frame_gap=difference('target_sse',other)if k.endswith('_batch')else None,
                  source_counts=json.dumps(dict(by_source),sort_keys=True)))
        for val,o,u in zip(values,pairs,other):
            selected.append(dict(group=k,name=val['name'],source=val['source'],sha=val['sha'],step=val['step'],zidx=val['zidx'],
                bytes=val['size'],relative=val['size']-o['size'],score=val['score'],same=int(val['sha']==u['sha'])))
    full=dict(rows=stats,reference=reference,max_bytes=a['max_bytes'],n=n,arch=a['arch'])
    if write:
        (base_dir/'pooled.json').write_text(json.dumps(full,indent=1,allow_nan=False))
        output(base_dir/'budget.csv',stats);output(base_dir/'decisions.csv',selected)
    else:
        from confirm_values import compare
        compare(full,j(base_dir/'pooled.json'),[])
    print(tab,n,'images',len(scores),'distinct decoded packets',len(selected),'choices matched')
    if write:
        for r in stats:print('%-23s %6.2f%% %+7.3fdB  %6.3fdB bg  %3d above cap'%(r['method'],r['rate_pct'],r['target_gain'],r['bg_gain'],r['over']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tab');p.add_argument('reference')
    study(**vars(p.parse_args()))
