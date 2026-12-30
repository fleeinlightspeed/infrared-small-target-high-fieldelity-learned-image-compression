"""Independent recomputation from the archived Saturday tables. No inference or training."""
from collections import defaultdict
import json,math
import numpy as np
from report import ROOT,load,compare,save_csv,read
from older_check import tab
from side_check import parse,db
from check_legacy import hashfile

old=ROOT.parent/'phase664'
source=ROOT/'assets/saturday/original'
def models(test):
    f=source/'filter';settings=read(f/'settings.json');checks=read(f/'inputs.json')
    hist=read(f/'history.json');model=read(f/'model.json')
    assert hashfile(f/'epoch_100.pt')==model['sha']
    assert model['parameters']==settings['parameters']==36460
    assert len(hist)==settings['epochs']==100
    assert [r['epoch'] for r in hist]==list(range(1,101))
    ids=[r['name'] for r in checks]
    assert len(set(ids))==len(checks)==model['train']==settings['train']==663
    assert not set(ids)&set(test)
    assert all(len(q[k])==64 for q in checks for k in ['reconstruction','profile'])
    b=read(source/'block_fit/fit.json')
    assert [q['name'] for q in b['rows']]==ids
    assert all(q['pixels']==t['pred'] for q,t in zip(b['rows'],checks))
    scores=np.array([q['block'] for q in b['rows']]).sum(0)
    assert np.allclose(scores,b['scores'],rtol=1.e-12,atol=1.e-8)
    for key,ref in [('baseline','base'),('three','three')]:
        assert math.isclose(sum(r[key] for r in b['rows']),b[ref],rel_tol=1.e-10)
    assert b['limits'][int(scores.argmin())]==b['limit']
    c=read(source/'calibration/fit.json')
    sizes=np.array([q['sizes'] for q in c['rows']]).sum(0).tolist()
    extra=sum(q['extras'] for q in c['rows'])
    assert len(c['rows'])==96 and len({q['name'] for q in c['rows']})==96
    assert all(v['name'] in ids for v in c['rows'])
    assert c['sizes']==sizes and c['extras']==extra
    sel=min(range(len(sizes)),key=lambda k:(abs(sizes[k]+extra-sizes[0]),k))
    assert sizes[sel]+extra-sizes[0]==c['delta'] and c['widths'][sel]==c['width']
    d=read(source/'fold_fit/fit.json')
    best=min(d['rows'],key=lambda q:(q['model'],q['texture'],q['bits'],q['step']))
    assert d['rows'][d['selection']]==best
    assert all(best[k]==d['profile'][k] for k in ['texture','bits','step'])
    assert d['fit']+d['valid']==d['final']==663
    return dict(filter_sha=model['sha'],epochs=len(hist),training=len(ids),overlap=0,block_candidates=len(scores),
                limit=b['limit'],fold_candidates=len(d['rows']),fold_fit=d['fit'],fold_val=d['valid'],fold_selection=d['selection'],
                profile=d['profile'],rate_subset=c['n'],widths=len(sizes),width=c['width'],offset=c['delta'])
def main():
    order='A Blind One Three Guided Block Center Fold Slim Aligned AlignedNet BudgetBlock BudgetCenter BudgetFold'.split()
    primary=['A','Blind','Slim']
    control={'Blind':'A','Three':'One','Guided':'Three','Block':'Three','Center':'Three','Fold':'Center',
             'Aligned':'Slim','AlignedNet':'Aligned','BudgetBlock':'Aligned','BudgetCenter':'Aligned','BudgetFold':'BudgetCenter'}
    merged={};length=0
    for d in ['block664','budget664','phase664']:
        data=list(parse(ROOT.parent/d/'details.csv'))
        assert len({(r['name'],r['label']) for r in data})==len(data)
        length+=len(data)
        for r in data:
            k=r['name'],r['label']
            if k in merged:assert r==merged[k],k
            merged[k]=r
    assert len(merged)==664*len(order)
    names=[r['name'] for r in data if r['label']=='A']
    assert len(names)==len(set(names))==664
    aa=[merged[n,'A'] for n in names]
    ref=load('E01','test')[0]
    assert names==[r['name'] for r in ref]
    components=defaultdict(list)
    for t in tab(old/'instances.csv'):
        components[t['name'],t['label']].append((int(t['obj']),int(t['area']),float(t['mse'])))
    assert set(components)==set(merged)
    for k,values in components.items():
        assert sum(y for x,y,z in values)==merged[k]['target']
        assert math.isclose(sum(y*z for x,y,z in values),merged[k]['sse'],rel_tol=1e-10,abs_tol=1e-7),k
        assert [(x,y) for x,y,z in values]==[(x,y) for x,y,z in components[k[0],'A']]
    for r in ref:
        assert [j['area'] for j in r['objects']]==[y for x,y,z in components[r['name'],'A']]
    extras={}
    for t in tab(old/'side.csv'):
        k=(t['name'],t['mode'],t['profile'])
        assert k not in extras
        extras[k]=t
    assert len(extras)==7*664
    formats={'One':('ordinary','1'),'Three':('ordinary','3'),'Guided':('ordinary','3'),'Block':('block_ordinary','3'),
             'Center':('fold_ordinary','3'),'Fold':('fold_ordinary','3'),'Aligned':('matched','3'),'AlignedNet':('matched','3'),
             'BudgetCenter':('fold_matched','3'),'BudgetFold':('fold_matched','3'),'BudgetBlock':('block_matched','3')}
    stats=[]
    for tag in order:
        arr=[merged[n,tag] for n in names]
        core='Slim' if tag in ['Slim','Aligned','AlignedNet'] or tag.startswith('Budget') else 'A'
        added=0
        if tag not in primary:
            for r in arr:
                t=extras[(r['name'],*formats[tag])]
                base=merged[r['name'],core]['size']
                assert int(t['base'])==base and int(t['bytes'])==r['size']==base+int(t['extra']),(r['name'],tag)
                added+=int(t['extra'])
        parent=control.get(tag,'A')
        other=[merged[n,parent] for n in names]
        if tag in ('Blind','Guided','AlignedNet','Fold','BudgetFold'):
            assert all(x['sha']==y['sha'] for x,y in zip(other,arr)),tag
        use=[x['size']<=y['size'] for x,y in zip(arr,aa)]
        after=[x if ok else y for x,y,ok in zip(arr,aa,use)]
        diff=compare(other,arr);all_images=compare(aa,arr);gate=compare(aa,after)
        stat=dict(method=tag,n=len(arr),reference=parent,all_bytes=sum(t['size'] for t in arr),added=added,
                  over=use.count(False),equal_bytes=sum(x['size']==y['size'] for x,y in zip(aa,arr)),raw=all_images['delta'],
                  raw_lo=all_images['lo'],raw_hi=all_images['hi'],bg=db(aa,arr,'bg'),under_cap=gate['delta'],
                  cap_lo=gate['lo'],cap_hi=gate['hi'],cap_bg=db(aa,after,'bg'),cap_win=gate['win'],cap_tie=gate['tie'],cap_loss=gate['loss'],
                  cap_bytes=sum(x['size'] for x in after),**diff)
        stats.append(stat)
        print('{method:>13} raw {raw:+.3f} B {all_bytes} over {over} gate {under_cap:+.3f}, vs {reference} {delta:+.3f}'.format(**stat))
    summary=dict(table_rows=length,distinct_records=len(merged),methods=len(order),images=len(names),
                 objects=sum(len(t) for t in components.values()),sides=len(extras),training_inputs=models(names))
    save_csv(ROOT/'saturday_archive.csv',stats)
    (ROOT/'saturday_archive.json').write_text(json.dumps(summary,ensure_ascii=False,indent=1)+'\n')
    print({k:v for k,v in summary.items() if k!='training_inputs'})
if __name__=='__main__':main()

