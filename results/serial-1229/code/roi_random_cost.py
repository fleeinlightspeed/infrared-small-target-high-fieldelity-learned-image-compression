"""Verify which training exposures were matched. Decompose replay drift on the scored 64."""
from report import ROOT,read,load,save_csv,ratio,vector
import numpy as np

def run():
    out=[];hist={};labels={}
    for k,source in [('N11','N01'),('N12','C01'),('N13','M01'),('N14','W01'),('N21','N02'),('N22','C02'),('N23','M02'),('N24','W02')]:
        d=ROOT/'runs'/k
        if not (d/'hold/verified.json').exists():continue
        cfg=read(d/'action_config.json');cmp=read(d/'comparison.json')
        old=ROOT/'assets/recovered/roi-random-grpo-1228/primary'/source
        assert source==cmp['tag'] and cfg['seed']==20300+int(source[-1])
        rows=read(old/'epochs/epoch_030.json')['rows'];ref={v['name']:v for v in rows}
        base,z=load(k,'hold')
        was=[ref[v['name']]for v in base]
        assert all(a['sha']==b['base_sha'] and a['sse']==b['base_sse'] for a,b in zip(base,was))
        total=vector(base).sum()
        matches=[t['match']for t in cmp['epochs']]
        item=dict(arm=k,source=source,matched_params=sum(matches),recorded_epochs=len(matches),
            first_unequal=next((i for i,z0 in enumerate(matches)if not z0),None),actor_identical=cmp['actor_exact'],
            halt_identical=cmp['policy_exact'],initial_weights=cfg['init_trainable_sha'],pool=sum(cfg['visit_sizes']),
            n_steps=sum(r['steps'] for r in cmp['epochs']),epochs=cfg['epochs'],seconds_train=cmp['training_s'],
            seconds_total=cmp['total_s'],original_gain=ratio(total,vector(was).sum()),gain=ratio(total,vector(z).sum()),
            equal_streams=sum(r['sha']==s['sha'] for r,s in zip(was,z)),equal_decodes=sum(r['luma_sha']==s['luma_sha'] for r,s in zip(was,z)),
            changed_return=sum((r['reason']=='bytes')!=(s['reason']=='bytes') for r,s in zip(was,z)),
            late=None,terminal_labels=None,train_slots=cfg['epochs']*cfg['total_per_epoch'],student_slots=cfg['epochs']*cfg['student_per_epoch'])
        path=ROOT/'random_replay'/k/source/'action'
        if path.is_dir():
            stats=[read(path/('epoch_%03d.json'%n)) for n in range(1,31)]
            for i,r in enumerate(stats,1):
                assert r['epoch']==i and r['seen']==13555 and r['visits']==2711 and r['demos']==10844
                assert r['hash']==cmp['epochs'][i]['fingerprint'] and r['steps']==cmp['epochs'][i]['steps']
                assert r['visit_seed']==cfg['seed']*1000+i and sum(r['by_round'])==2711
            item.update(late=sum(r['late']for r in stats),terminal_labels=sum(r['stops']for r in stats))
            labels[k]=[[r[t]for t in ['steps','visit_seed','lr','by_round','late','stops','distinct']] for r in stats]
        hist[k]=cfg;out.append(item)
        print(k,source,'steps',item['n_steps'],'gain %.4f'%item['gain'],'same files',item['equal_streams'],'late',item['late'])
    for i in ('1','2'):
        trio=[k for k in ['N'+i+q for q in '123'] if k in hist]
        assert len({hist[k]['init_trainable_sha']for k in trio})<=1
        m='N'+i+'3';w='N'+i+'4'
        if w in hist:
            for field in ('lr','batch','share','visits','visit_sizes','epochs','temperature','seed','names'):
                assert hist[w][field]==hist[m][field]
            if w in labels:assert labels[m]==labels[w]
    save_csv(ROOT/'roi_random_exposures.csv',out)
if __name__=='__main__':run()
