"""Separate teacher one-step preferences from learned stopping decisions."""
import numpy as np
from collections import defaultdict
import torch
from shared28 import read,load
from measure_fraction import write_csv


def query_table(root,tags,out):
    seen=defaultdict(set)
    rows=[]
    base=read(root/'reference/labels.json')
    for tag in sorted(tags):
        if tag.startswith('W'):
            continue
        meta=read(root/tag/'visits/plan.json')
        labels=load(root/tag/'labels.pt')
        stats=read(root/tag/'visits/complete.json')['totals']['fit']
        items=defaultdict(list)
        for name,r in labels.items():
            path=r['path']
            natural=meta['normal_stops'][name]
            for j,t in enumerate(r['times']):
                score=r['logits'][j]
                idx=r['ids'][j]
                teacher_stops=bool(r['stop'][j])
                have_move=t<len(path)
                same=False
                support=False
                if have_move:
                    ix,change=path[t]
                    step=ix%256*640+ix//256*2+int(change>0)
                    same=not teacher_stops and int(idx[score.argmax()])==step
                    support=bool((idx[score.isfinite()]==step).any())
                key=(name,t,tuple(sorted(tuple(x) for x in path[:t])))
                off=sorted(path[:t])!=sorted(base[name]['moves'][:t])
                item=(not key in seen[tag[0]],off,teacher_stops,have_move,same,support,t>=16)
                before='earlier' if t<natural else 'at_stop' if t==natural else 'later'
                items['all'].append(item)
                items[before].append(item)
                if t>0:
                    items['not_start'].append(item)
                seen[tag[0]].add(key)
        assert len(items['all'])==stats['selected']
        for point in ['all','not_start','earlier','at_stop','later']:
            data=np.asarray(items[point],dtype=np.int64).reshape(-1,7)
            new,off,stop,actual,match,support,late=map(int,data.sum(0))
            if point=='all':
                assert (off,stop,late)==(stats['off_path'],stats['stops'],stats['late'])
            rows.append(dict(model=tag,stage=point,states=len(data),unique_new=new,
                 visited_before=len(data)-new,off_demonstration=off,g32_stop=stop,
                 g32_move=len(data)-stop,student_move=actual,same_move=match,
                 move_in_support=support,late=late,
                 move_agreement=match/actual if actual else None,
                 support_rate=support/actual if actual else None))
    write_csv(out/'teacher_relabels.csv',rows)
    return rows
