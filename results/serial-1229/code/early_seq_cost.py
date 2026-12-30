"""Decode aggregate training counters without assigning the initial L to an edit.

Each seq_reinforce step calls g_s once on a batch of four. Each sampled image
also has one initial evaluation, even if everyone stops. seq_grpo computes
this initial evaluation and a real L packet only for groups with >=1 edit.
"""
from report import ROOT,save_csv,read
import json
def check(k):
    path=ROOT/'runs'/k
    q=read(path/'early_audit.json')
    fit=path/'fit'
    seq=[json.loads(s) for s in (fit/'order.jsonl').read_text().splitlines()]
    logs=[json.loads(s) for s in (fit/'metrics.jsonl').read_text().splitlines()]
    config=read(fit/'config.json')
    c=config['args'];g=c['group']
    assert g==4 and len(logs)==len(seq)
    assert q['updates']==logs[-1]['updates'] and q['init']
    rows=[]
    for j,step in enumerate(logs):
        prev=logs[j-1] if j else {}
        calls,total,allwrites,updates=[step[f]-prev.get(f,0) for f in ('synth_calls','reconstructions','terminal_encodes','updates')]
        singles,mod=divmod(g*calls-total,g-1)
        batches=calls-singles
        assert mod==0 and 0<=singles<=len(seq[j]) and 0<=batches<=singles*c['steps']
        if c['mode']=='seq':
            assert singles==len(seq[j])
        else:
            assert batches>=singles
        if c['mode']=='process':
            base=singles
            assert singles<=allwrites-base<=g*singles and updates%c['passes']==0 and updates<=c['passes']*singles
        else:
            assert c['mode']=='seq' and allwrites==0 and updates==len(seq[j])
            base=0
        rows.append(dict(arm=k,epoch=j+1,mode=c['mode'],steps=c['steps'],lr=config['lr'],groups=len(seq[j]),group=g,
            trajectories=len(seq[j])*g,synthesis_calls=calls,synthesis_images=total,initial_evaluations=singles,
            edit_batches=batches,initial_packets=base,edited_packets=allwrites-base,all_packets=allwrites,
            updates=updates,seconds=round(step['seconds']-prev.get('seconds',0),3),gain_after_final=q['gain']))
    print(k,{col:sum(r[col] for r in rows) for col in ('groups','trajectories','synthesis_images','initial_packets','edited_packets','updates')})
    return rows
def run():
    keys=['Q13','Q14','Q15','Q16']
    table=[]
    for k in keys:
        if (ROOT/'runs'/k/'early_audit.json').exists():table+=check(k)
    if table:save_csv(ROOT/'early_seq_cost.csv',table)
if __name__=='__main__':run()
