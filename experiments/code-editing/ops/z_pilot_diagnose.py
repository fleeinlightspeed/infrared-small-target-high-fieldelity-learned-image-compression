"""Post-hoc descriptive checks of existing states only. No modified decisions or new probes."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import torch
from z_pilot_eval import write_table

EPS=1.e-4

def check(root):
    with (root/'fit/states.csv').open(encoding='utf-8-sig') as f:
        table=list(csv.DictReader(f))
    rows=[]
    for i in range(24):
        im=torch.load(root/'raw'/f'{i:02d}.pt',weights_only=True,map_location='cpu')
        delta={}
        last=None
        for t,r in enumerate(im['rows']):
            entry=table[len(rows)]
            assert entry['name']==im['name'] and int(entry['step'])==t
            keys=[tuple(k) for k in r['keys'].tolist()]
            bank={key for key,v in zip(keys,r['valid'].tolist()) if v}
            zkeys=[tuple(k) for k in r['zkeys'].tolist()]
            zkey=zkeys[r['choice']] if r['choice']>=0 else None
            def undo(k):
                return bool(k and delta.get(k[0],0)*k[1]<0)
            row=dict(name=im['name'],fold=im['fold'],step=t+1,edit=int(zkey is not None),
                     z_undo=int(undo(zkey)),z_undo_offered=int(any(map(undo,zkeys))),
                     undo_available=int(any(map(undo,bank))),matched=int(int(entry['mapped'])>0),
                     observed_edits=sum(abs(v) for v in delta.values()),teacher_gain=float(entry['z_gain']))
            for method in ['student','proxy']:
                j=int(entry[method+'_choice'])-1
                choice=keys[j] if j>=0 else None
                assert choice is None or choice in bank
                dest=delta.get(choice[0],0) if choice else 0
                row.update({method+'_undo':int(undo(choice)),method+'_undo_prev':int(undo(choice) and
                           last is not None and choice[0]==last[0] and choice[1]==-last[1]),
                           method+'_undo_to_base':int(undo(choice) and dest+choice[1]==0),
                           method+'_choice_id':choice[0] if choice else -1,
                           method+'_sign':choice[1] if choice else 0,method+'_prior_change':dest,
                           method+'_edit_in_z':int(choice is not None and choice in zkeys)})
                if 'truth' in r:
                    gain=float(entry[method+'_gain'])
                    assert abs(gain-(r['last']-float(r['truth'][j,0]) if choice else 0))<1.e-6
                    row[method+'_gain']=gain
                    row[method+'_harm']=int(gain < -EPS)
            if 'truth' in r:
                gains=r['last']-r['truth'][:,0].double()
                valid=r['valid']
                best=max(0.,float(gains[valid].max()))
                assert abs(best-float(entry['oracle']))<1.e-6
                row.update(best=best,beats_z=int(best>row['teacher_gain']+EPS),
                           ties_z=int(abs(best-row['teacher_gain'])<=EPS),
                           trailing_z=int(best<row['teacher_gain']-EPS),
                           positive_edits=int((gains[valid]>EPS).sum()),
                           union_loss=max(0.,row['teacher_gain']-best),
                           ranking_loss=best-row['student_gain'])
            rows.append(row)
            if zkey is not None:
                delta[zkey[0]]=delta.get(zkey[0],0)+zkey[1]
            last=zkey
    assert len(rows)==len(table)
    return rows


def stats(rows):
    n=len(rows)
    if not n:
        return {'n':0}
    d=dict(n=n)
    for k in ('edit','matched','z_undo','z_undo_offered','undo_available','beats_z','ties_z','trailing_z',
              'positive_edits','student_undo','student_undo_prev','student_undo_to_base','student_harm',
              'proxy_undo','proxy_harm','student_edit_in_z'):
        if k in rows[0]:
            d[k]=sum(r[k] for r in rows)
    for k in ('student_gain','proxy_gain','teacher_gain','best','ranking_loss','union_loss'):
        if k in rows[0]:
            d[k]=float(np.mean([r[k] for r in rows]))
    if 'student_gain' in rows[0]:
        d['positive']=sum(r['student_gain']>EPS for r in rows)
        d['median_student']=float(np.median([r['student_gain'] for r in rows]))
    return d


def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    rows=check(a.root)
    fit=[r for r in rows if r['fold']=='fit']
    hold=[r for r in rows if r['fold']=='hold']
    scopes={'fit':fit,'hold':hold,'first':[r for r in hold if r['step']==1],
            'later':[r for r in hold if r['step']>1],
            'after4':[r for r in hold if r['step']>4],
            'matched':[r for r in hold if r['matched']],
            'missed':[r for r in hold if r['edit'] and not r['matched']],
            'no_op':[r for r in hold if not r['edit']],
            'undo':[r for r in hold if r['student_undo']],
            'not_undo':[r for r in hold if not r['student_undo']]}
    for lo,hi in [(1,4),(5,8),(9,16)]:
        scopes[f'{lo}-{hi}']=[r for r in hold if lo<=r['step']<=hi]
    info={k:stats(v) for k,v in scopes.items()}
    info['images_undo']=len(set(r['name'] for r in scopes['undo']))
    a.out.mkdir(exist_ok=True,parents=True)
    write_table(a.out/'diagnosis.csv',rows)
    (a.out/'diagnosis.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:info[k] for k in ('fit','hold','undo','no_op','images_undo')},indent=2))


if __name__=='__main__':
    main()
