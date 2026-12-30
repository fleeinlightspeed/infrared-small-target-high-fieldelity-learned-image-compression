"""End-to-end action-learning cost accounting, excluding cache preparation."""
import json,math
from report import ROOT,read,save_csv
def stats(arm):
    folder=ROOT/'runs'/arm/'fit'
    c=read(folder/'config.json')
    a=c['args'];n=len(c['fit']); assert n==583
    assert c['fit']==training['fit'] and c['hold']==training['hold']
    log=[json.loads(r) for r in (folder/'metrics.jsonl').read_text().splitlines()]
    if 'updates' in log[-1]:
        steps=log[-1]['updates']
        if arm in ('M07','M08','M09'):
            assert steps==3374
        else: assert steps==a['epochs']*math.ceil(n/c['batch'])*c['passes']
    else:
        steps=a['warm']*math.ceil(n/a['warm_batch'])+a['epochs']*math.ceil(n/a['batch'])*(a.get('passes') or 2)
    return steps,log[-1]['seconds']
training=read(ROOT/'runs/T02/fit/config.json')
def generate():
    stems={'E00':'T02 D02 D04','E02':'','E04':'','T01':'T01','T02':'T02','D01':'T02 D01',
           'D02':'T02 D02','D03':'T02 D02','D05':'T02 D02 D04',
           'U01':'U01','U02':'T02 U02','U03':'T01 U03','U04':'T02 U04','U05':'T02 U05','U06':'T01 U06',
           'U07':'T02 U07','U08':'U08','U09':'T02 D02 U09','U10':'U01 U10','U11':'T02 U11',
           'U12':'T02 U12','U13':'T01 U13','U14':'T02 U04 U14','U15':'T02 U05 U15',
           'U16':'U16','U17':'T02 U17','U18':'U18','U19':'U19','T05':'T05','T06':'T06',
           'M01':'M01','M02':'M01 M02','M03':'M01 M02 M03','M04':'M04','M05':'M04 M05',
           'M06':'M04 M05 M06','M07':'M07','M08':'M08','M09':'M09'}
    table=[]
    for k,ch in stems.items():
        path=ROOT/'runs'/k/'hold/verified.json'
        if not path.exists():continue
        m=read(path)['metrics']
        work=[stats(x) for x in ch.split()]
        table.append(dict(arm=k,stages=ch,updates=sum(v[0] for v in work),
            training_s=round(sum(v[1] for v in work),3),gain=m['gain'],encoder_ms=m['ms'],worse=m['worse']))
    save_csv(ROOT/'action_cost.csv',table)
    for row in table:
        if row['arm'] in ('E00','T01','U04','U08','U16','U17'): print(row)
if __name__=='__main__':generate()
