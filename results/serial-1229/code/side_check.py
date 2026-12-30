"""Compare replayed A streams to the 664-image archive. Do not use these to select R4."""
from report import ROOT,save_csv,compare
from pathlib import Path
import csv,math,numpy as np,sys
def parse(file):
    with file.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            r.update(sse=float(r['target_sse']),bg=float(r['bg_sse']),predicted=0,
                     target=int(r['target_px']),size=int(r['bytes']))
            yield r
def db(x,y,key='sse'):
    return 10*math.log10(sum(r[key] for r in x)/sum(r[key] for r in y))
def check(arm):
    full={}
    for name in ('phase664','budget664'):
        for r in parse(ROOT.parent/name/'details.csv'):
            k=(r['name'],r['label'])
            if k in full:
                for f in ('sha','luma_sha','size','sse','bg','target'):
                    assert full[k][f]==r[f],(k,f)
            full[k]=r
    arrays={}; ids={}
    for path in sorted((ROOT/'runs').glob('*/side.csv')):
        from packet_audit import inspect
        inspect(path)
        records=list(parse(path)); tag=records[0]['label']
        assert len(records)==len({r['name'] for r in records})==664
        assert (path.parent/'status').read_text().strip()=='0'
        for r in records:
            assert r['label']==tag
            archived=full[r['name'],tag]
            for f in ('sha','luma_sha','size','sse','bg','target'):
                assert archived[f]==r[f],(tag,r['name'],f,archived[f],r[f])
        arrays[tag]=records
        ids[tag]=path.parent.name
    a=arrays['A']
    summary=[]
    for tag,records in arrays.items():
        totals=sum(r['size'] for r in records)
        basebytes=sum(r['size'] for r in a)
        excess=np.array([r['size']-b['size'] for r,b in zip(records,a)])
        ref=dict(Guided='Three',Blind='A',Three='One',Block='Three',Center='Three',Fold='Center',
                 Aligned='Slim',AlignedNet='Aligned',BudgetCenter='Aligned', BudgetFold='BudgetCenter',BudgetBlock='Aligned').get(tag,'A')
        when_strict=[s if d<=0 else b for s,d,b in zip(records,excess,a)]
        contrasts=compare(arrays[ref],records)
        vs_base=compare(a,records)
        gated=compare(a,when_strict)
        additional=sum(int(r['bytes'])-int(r['primary']) for r in records)
        summary.append(dict(arm=ids[tag],mode=tag,verified=len(records),gain=db(a,records),bg=db(a,records,'bg'),
                            low=vs_base['lo'],high=vs_base['hi'],total=totals,total_A=basebytes,over=int(sum(excess>0)),
                            with_A_fallback=db(a,when_strict),fallback_bytes=sum(s['size'] for s in when_strict),
                            gated_low=gated['lo'],gated_high=gated['hi'],gated_bg=db(a,when_strict,'bg'),
                            gate_win=gated['win'],gate_tie=gated['tie'],gate_loss=gated['loss'],added=additional,
                            reference=ref,**contrasts))
    save_csv(ROOT/'side664.csv',summary)
    item=next(r for r in summary if r['arm']==arm)
    print('{arm} {mode} identical {verified} gain {gain:+.4f} bg {bg:+.4f} bytes {total}/{total_A} over {over} after A {with_A_fallback:+.4f}, vs {reference} {delta:+.4f} [{lo:+.4f},{hi:+.4f}]'.format(**item))
if __name__=='__main__':check(sys.argv[1])
