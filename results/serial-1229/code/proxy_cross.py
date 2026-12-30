"""Account for historical schedule × initial-estimator comparisons on identical file scoring."""
from report import ROOT,read,save_csv,compare,aligned,load
from factors import contrast
import json,sys
def run():
    cells={
        'S24':['P10','P12','I05','P13'],
        'R2':['P14','P15','I03','P11'],
        'R4':['P05B','P02','P09','P03']}
    models=['proxy','latent','scaled','split']
    rows=[]
    shared={}
    for schedule,ids in cells.items():
        for model,arm in zip(models,ids):
            cfg=read(ROOT/f'runs/{arm}/hold/config.json')
            j=cfg['jobs'][0]
            old=read(ROOT/'runs'/arm/'historical.json')
            assert old['identical']==64 and old['reference']==schedule+'_roi_zero_'+model
            assert j['policy']==schedule and j['observation']=='zero'
            assert ('refiner' in j)==(schedule!='S24')
            assert j['sha256']==shared.setdefault(model,j['sha256'])
            m=read(ROOT/f'runs/{arm}/hold/verified.json')['metrics']
            rows.append(dict(schedule=schedule,model=model,arm=arm,gain=m['gain'],worse=m['worse'],
                             delta='refiner' in j,stable=j.get('stable_ties',False),sha=j['sha256'],ms=m['ms']))
    save_csv(ROOT/'proxy_cross.csv',rows)
    for r in rows:print(r['schedule'],r['model'],round(r['gain'],4))
    pairs=[]
    for i in (0,1,3):
        d=contrast({cells['R4'][2]:1,cells['R4'][i]:-1,cells['R2'][2]:-1,cells['R2'][i]:1})
        print('R4 vs R2, scaled vs',models[i],'{value:+.4f} [{lo:+.4f},{hi:+.4f}]'.format(**d))
        pairs.append(dict(model=models[i],**d))
    save_csv(ROOT/'proxy_interaction.csv',pairs)
if __name__=='__main__': run()
