"""Offline cross-check of student-visited state collections."""
import argparse
import json
from pathlib import Path
import torch
from markov import action_id
from labels import digest,FROZEN_SHA


def run(root,idx):
    src=root/f'r{idx}'
    meta=json.loads((src/'manifest.json').read_text())
    summary=json.loads((src/'complete.json').read_text())
    assert digest(src/'manifest.json')==summary['manifest']
    assert digest(root/'encoded/labels.json')==meta['labels'] and meta['config']==FROZEN_SHA
    ref=json.loads((root/'encoded/labels.json').read_text())
    data=torch.load(root/f'labels{idx}.pt',weights_only=True,map_location='cpu')
    assert set(data)==set(meta['names'])
    report={}
    for group in meta['groups']:
        assert group in ('fit','val')
        names=[n for n,r in data.items() if r['group']==group]
        assert set(names)=={n for n,r in ref.items() if r['group']==group and r['moves']}
        total=initial=stop=student_stop=match=match0=changed=late=early=0
        for name in names:
            rec=data[name]
            assert name==rec['name'] and rec['student']==meta['student']
            moves=rec['path']
            assert len({i for i,d in moves})==len(moves)<=rec['cap']<=32
            assert all(0<=i<81920 and abs(d)==1 for i,d in moves)
            student_stop+=int(len(moves)<rec['cap'])
            hist=list(map(tuple,ref[name]['moves']))
            for j,t in enumerate(rec['times']):
                assert 0<=t<=len(moves) and t<rec['cap']
                total+=1
                initial+=int(t==0)
                changed+=int(t>0 and set(map(tuple,moves[:t]))!=set(hist[:t]))
                ids=rec['ids'][j]
                z=rec['logits'][j]
                valid=ids[z.isfinite()].tolist()
                active={i//2 for i in valid}
                assert len(active)==len(valid) and all(0<=i<163840 for i in valid)
                assert not active.intersection(i%256*320+i//256 for i,d in moves[:t])
                ending=rec['stop'][j].item()
                assert ending==bool(rec['stop_logit'][j]>=z.max())
                stop+=int(ending)
                late+=int(t>=16)
                early+=int(0<t<16)
                if t==len(moves):
                    hit=ending
                else:
                    i,d=moves[t]
                    hit=not ending and i%256*640+i//256*2+int(d>0)==int(ids[z.argmax()])
                match+=int(hit)
                match0+=int(t==0 and hit)
                if t==0 and rec['cap']>=8:
                    i,d=hist[0]
                    assert not ending and i%256*640+i//256*2+int(d>0)==int(ids[z.argmax()])
        totals=dict(images=len(names),states=total,origins=initial,stops=stop,
                    student_stop=student_stop,matches=match)
        assert totals==summary['totals'][group]
        report[group]=dict(**totals,noninitial=total-initial,off_path=changed,
                           after_move_matches=match-match0,early=early,late=late)
    print(idx,report,flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--rounds',type=int,nargs='+',default=[0,1])
    a=p.parse_args()
    torch.set_num_threads(2)
    out={i:run(a.root,i) for i in a.rounds}
    (a.root/'audit_labels.json').write_text(json.dumps(out,indent=2))
