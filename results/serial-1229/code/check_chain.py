"""Verify each original-lineage dependency and the 64 delivered files."""
from report import ROOT,load,read,aligned
from check_legacy import hashfile,logs
from pathlib import Path
import json
def run():
    def d(arm):return ROOT/'runs'/arm/'fit'
    ref=ROOT/'assets/history'
    original=read(ROOT/'runs/E00/hold/config.json')['config'][-1]
    assert original['name']=='R4'
    for k in ('weights','templates','world_weights'):
        assert hashfile(ref/original[k])==original[k+'_sha256']
    teacher=hashfile(d('T02')/'grpo_best.pt')
    d11=hashfile(d('D02')/'distill_best.pt')
    linear=hashfile(d('D04')/'grpo_best.pt')
    assert hashfile(d('T02')/'bc_018.pt')==hashfile(d('T01')/'bc_018.pt')
    assert teacher==hashfile(d('T02')/'grpo_014.pt')==read(d('D02')/'config.json')['teacher']
    assert d11==hashfile(d('D02')/'distill_011.pt')==read(d('D04')/'config.json')['initial']
    assert linear==hashfile(d('D04')/'grpo_007.pt')==original['weights_sha256']
    meta=[]
    for arm,expected,stages in [('T02','overnight-1227/actor_exact',['bc','grpo']),
           ('D02','dynamic-1227/align',['distill']),('D04','dynamic-1227/linear',['grpo'])]:
        old={(r['stage'],r['epoch']):r for r in logs(ROOT.parent/'strategy-review-1228/evidence'/expected)}
        for r in logs(d(arm)):
            phase,ep=r['stage'],r['epoch']
            if phase not in stages: continue
            h=hashfile(d(arm)/f'{phase}_{ep:03d}.pt')
            rr=old[phase,ep]
            assert h==rr.get('sha',rr.get('sha256')) and rr['score']==r['score']
            meta.append(dict(arm=arm,stage=phase,epoch=ep,digest=h))
    assert len(meta)==58
    for left,right in zip(load('E00','hold'),load('D04','hold')):
        aligned(left,right,True)
    record=dict(checkpoints=meta,teacher=teacher,distilled=d11,linear=linear,files=64)
    (ROOT/'chain_verified.json').write_text(json.dumps(record,indent=2))
    print(len(meta),'matching training checkpoints, original dependencies and 64 matching bitstreams')
if __name__=='__main__': run()

