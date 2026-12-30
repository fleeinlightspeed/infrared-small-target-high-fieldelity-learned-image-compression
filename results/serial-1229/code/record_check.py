"""Index serial GPU runs, plans, decisions and results. No job submission."""
from report import ROOT,read,load,save_csv,aligned,verify
from check_legacy import hashfile
from datetime import datetime,timezone
from collections import Counter
import json,re
def stamp(dt):
    if not dt:return None
    return datetime.fromisoformat(dt.replace(' UTC','+00:00').replace('Z','+00:00'))
def dates(path):
    if not path.exists():return None
    found=re.search(r'(?m)^(2026-\d+-\d+ \d+:\d+:\d+ UTC)',path.read_text())
    return found[1] if found else ''
def run():
    plans={p.stem[:-5]:p for p in (ROOT/'notes').glob('*-plan.md')};items=[];pending=[]
    for path in sorted((ROOT/'runs').glob('*/start')):
        d=path.parent;k=d.name
        if not (d/'end').exists():
            pending.append(k);continue
        start=path.read_text().strip();end=(d/'end').read_text().strip()
        assert stamp(start)<=stamp(end)
        note=ROOT/'notes'/(k+'.md')
        assert k in plans and note.is_file() and len(note.read_text())>25
        state=int((d/'status').read_text())
        plan=plans[k]
        r=dict(arm=k,plan=dates(plan),start=start,end=end,decision=dates(note),exit_code=state,seconds=int((stamp(end)-stamp(start)).total_seconds()),
           evaluation='',images=0,protected=0,files=0,changes=0,zero_synthesis='',sha_plan=hashfile(plan),sha_note=hashfile(note),
           sha_command=hashfile(d/'command'),sha_log=hashfile(d/'run.log'))
        if r['plan'] and stamp(r['plan'])>stamp(start):print('later plan timestamp',k,r['plan'],start)
        if r['decision'] and stamp(r['decision'])<stamp(end):print('early decision timestamp',k,r['decision'],end)
        measurements=list(d.glob('*/verified.json'))
        if measurements:
            assert len(measurements)==1 and state==0
            f=measurements[0];m=read(f)['metrics'];split=m['split']
            assert m['arm']==k and m['start']==start and m['end']==end
            l,z=load(k,split)
            base=load('E01' if split=='test' else 'E00',split)[0]
            aligned(l,base,True);verify(k,split,l,z)
            n=len(l)
            calls=[e['reconstructions'] for e in z]
            assert all(int(q)==q and q>=0 for q in calls), k
            assert m['max_synth']==max(calls) and abs(m['synth']-sum(calls)/n)<1e-9, k
            if split=='test':assert not any(calls),k
            for a,b in zip(l,z):
                if b['reason']=='bytes':assert a['sha']==b['sha'],(k,b['name'])
                if a['sha']==b['sha']:
                    assert a['luma_sha']==b['luma_sha'] and a['sse']==b['sse'] and a['bg']==b['bg'],(k,b['name'])
            identical=sum(i['sha']==j['sha'] for i,j in zip(l,z))
            protected=sum(i['size']>=j['size'] for i,j in zip(l,z))
            assert m['n']==n==protected and m['oversize']==0 and m['L_equal']==identical
            cnt=len(list((f.parent/'frames').glob('*.flx')))
            assert cnt==2*n
            r.update(evaluation=split,images=n,protected=protected,files=cnt,changes=n-identical,zero_synthesis=int(m['max_synth']==0))
        items.append(r)
    items.sort(key=lambda v:v['start']);gaps=[]
    for a,b in zip(items,items[1:]):
        assert stamp(a['end'])<=stamp(b['start'])
        if a['decision'] and stamp(a['decision'])>stamp(b['start']):gaps.append([a['arm'],b['arm']])
    pending+=sorted(set(plans)-{r['arm'] for r in items}-set(pending))
    idx=dict(server_runs=len(items),status=Counter(v['exit_code'] for v in items),conditions=Counter(v['evaluation'] for v in items if v['images']),
         zero_call_conditions=sum(v['zero_synthesis']==1 for v in items),
         zero_call_by_split=Counter(v['evaluation'] for v in items if v['zero_synthesis']==1),
         deliveries_by_split={key:sum(v['images'] for v in items if v['evaluation']==key) for key in ('hold','test')},
         duration_seconds=sum(v['seconds'] for v in items),
         protected=sum(v['protected'] for v in items),delivered=sum(v['images'] for v in items),files=sum(v['files'] for v in items),
         distinct_from_L=sum(v['changes'] for v in items),plan_count=len(plans),without_complete_end=pending,
         overlap=0,earliest=items[0]['start'],last_complete=items[-1]['end'],
         absent_decision_times=[v['arm'] for v in items if not v['decision']],decision_after_next=gaps)
    print(idx)
    save_csv(ROOT/'serial_check.csv',items)
    (ROOT/'serial_check.json').write_text(json.dumps(idx,indent=1)+'\n')
if __name__=='__main__':run()
