"""Produce sensitivity and paired tables for frozen policies, without selecting models."""
from pathlib import Path
import argparse
from collections import defaultdict
import math
import numpy as np
from shared28 import read,write,load,digest
from measure_fraction import values,interval,gain,write_csv,resampling,metrics
from compare28 import columns,compare,late_effects,matched_averages
from diagnostics28 import training_stability
from risk28 import distribution


def group_info(root,tag):
    d=root/tag
    control=tag[0]=='W'
    source=root/('M'+tag[1:]) if control else d
    raw=read(source/'visits/complete.json')['totals']['fit']
    cfg=read(d/'action/config.json')
    audited=read(d/'audit_action.json')
    assert cfg['total_per_epoch']==13555 and cfg['student_per_epoch']==2711
    return dict(group=tag,corpus=source.name,seed=cfg['seed'],random_start=not control,
                states=raw['visited'],labels=raw['selected'],sampled_fraction=raw['ratio'],
                early_stop_seen=raw['student_stop'],mean_natural=raw['natural_length'],
                after_stop=raw['beyond_natural'],late=raw['late'],off_demo=raw['off_path'],
                teacher_stops=raw['stops'],teacher_agrees=raw['matches'],
                total_pool=audited['pool'],mean_late_trained=audited['mean_late'],
                mean_after_stop_trained=audited['mean_beyond'],updates=audited['total_updates'],
                seen=audited['exposure'],unused=audited['uncovered'],initial=audited['init'])


def extract(root,tag,rule='Best',cap=32):
    if tag=='P':
        records=read(root/'reference/previous_test.json')
        rule=tag
    elif tag=='GRPO':
        records=read(root/'grpo/test/rows.json')
        rule='Grpo'
    else:
        records=read(root/tag/'test/rows.json')
    rows=[r for r in records if r['method']==rule+'_'+str(cap)]
    assert len(rows)==664
    return rows


def compare_policies(arms):
    results=[]
    for i in sorted(set(tag[1:] for tag in arms if len(tag)==3)):
        for a,b in [('M','N'),('C','N'),('M','C'),('M','W')]:
            x,y=b+i,a+i
            if x not in arms or y not in arms:
                continue
            assert [r['name'] for r in arms[x]]==[r['name'] for r in arms[y]]
            p,q=values(arms[x],'sse'),values(arms[y],'sse')
            results.append(dict(model=y,reference=x,**columns('difference_db',p,q),
                                change_bytes=int(values(arms[y],'size').sum()-values(arms[x],'size').sum())))
    if 'GRPO' in arms:
        for ref in ('Seed','P'):
            p=values(arms[ref],'sse'); q=values(arms['GRPO'],'sse')
            results.append(dict(model='GRPO',reference=ref,**columns('difference_db',p,q),
                                change_bytes=int(values(arms['GRPO'],'size').sum()-values(arms[ref],'size').sum())))
    return results


def packet_table(tag,base,pred):
    assert [r['name'] for r in base]==[r['name'] for r in pred]
    x,y,old,now=values(base,'sse'),values(pred,'sse'),values(base,'size'),values(pred,'size')
    raw=values(pred,'trial_sse')
    steps=values(pred,'edits')
    assert (now<=old).all()
    return dict(model=tag,images=len(pred),gain_db=gain(x,y),trial_gain_db=gain(x,raw),
                bg_db=gain(values(base,'bg'),values(pred,'bg')),bytes=int(now.sum()),
                byte_delta=int(now.sum()-old.sum()),larger=int((now>old).sum()),
                trial_byte_delta=int((values(pred,'trial_bytes')-old).sum()),
                fallback=sum(r['reason']=='bytes' for r in pred),
                improved=int((y<x).sum()),same=int((y==x).sum()),worse=int((y>x).sum()),
                mean_steps=float(steps.mean()),mean_attempts=float(values(pred,'attempted').mean()),
                late_attempts=int((values(pred,'attempted')>16).sum()),late_effective=int((steps>16).sum()),
                pixels=int(values(base,'target').sum()),greater_2db=int(((x>0)&(y<=x*10**(-.2))).sum()),
                p90_steps=float(np.quantile(steps,.9)))


def summarise(root,tags,out,late=None,likelihood=True,rl=False):
    out.mkdir(exist_ok=True,parents=True)
    rows,avgs=compare(root,tags,out)
    if all((root/t/'audit_prefix.csv').is_file() for t in tags):
        import csv
        prefix_rows=[]
        for t in tags:
            with (root/t/'audit_prefix.csv').open() as stream:
                prefix_rows.extend(csv.DictReader(stream))
        write_csv(out/'stopping_targets.csv',prefix_rows)
    arms={tag:extract(root,tag) for tag in tags}
    arms['P']=extract(root,'P')
    base=[r for r in read(root/'reference/previous_test.json') if r['method']=='L']
    assert len(base)==664
    if rl:
        arms['GRPO']=extract(root,'GRPO')
        arms['Seed']=extract(root,read(root/'rl_seed.json')['seed']['group'])
    controls=[t for t in tags if t.startswith('W')]
    cold=[t for t in tags if t not in controls]
    if controls:
        tables={tag:{key:values(extract(root,tag,key.title()),'sse') for key in
                     ('best','stable','last')} for tag in cold}
        write_csv(out/'random_only_selection.csv',matched_averages(tables,cold))
    write_csv(out/'collection.csv',[group_info(root,t) for t in tags])
    pairs=compare_policies(arms)
    if pairs:
        write_csv(out/'paired_arms.csv',pairs)
    write_csv(out/'files.csv',[packet_table(t,base,p) for t,p in arms.items()])
    distribution(out,base,arms)
    from queries28 import query_table
    query_table(root,tags,out)
    import locations28
    locations28.summarize(root,tags,out,read(root/late) if late else None,rl)
    write_csv(out/'sensitivity_632.csv',[packet_table(t,base[32:],p[32:]) for t,p in arms.items()])
    # The late-step measurements were generated on validation only, separately
    # from the unmodified, byte-guarded policy evaluation.
    if late:
        late_effects(root,late,out)
        from stop_effect28 import offset_table
        offset_table(root,read(root/late),out)
        from stop_replay28 import terminal_scores
        terminal_scores(root,read(root/late),out)
    if likelihood:
        training_stability(root,tags,out)
    import paired_diagnostics28
    paired_diagnostics28.summarize(root,tags,out,late)
    import demo28
    write(out/'example.json',demo28.data(root,tags,rl))
    print('Compared',len(tags),'runs of 664 files per variant')
    return pairs


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('tags',nargs='+')
    p.add_argument('--late')
    p.add_argument('--no-likelihood',action='store_true')
    p.add_argument('--rl',action='store_true')
    a=p.parse_args()
    summarise(a.root,a.tags,a.out,a.late,not a.no_likelihood,a.rl)
