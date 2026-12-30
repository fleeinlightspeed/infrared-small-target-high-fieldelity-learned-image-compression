"""Extra paired analysis on frozen outcomes. Compare action training to the same execution with fixed rule."""
import sys,json
from confirm_multi import audit
from report import ROOT,read,load,aligned,save_csv
from confirm_effects import testid
def settings(x,split):
    c=read(ROOT/'runs'/x/split/'config.json')
    [job]=c['jobs']
    spec=next(d for d in c['config'] if d['name']==job['policy'])
    mode=spec['config'].pop('mode')
    weight=spec.pop('weights_sha256',None)
    spec.pop('weights',None)
    assert job.pop('name')==x
    assert job['policy']=='R4' and job['mode']=='roi' and job['observation']=='zero' and job['stable_ties'] and c['fast']
    assert job['refiner_sha256'] and job['sha256'] and spec['config']==dict(steps=32,rounds=4,spatial=True)
    return dict(job=job,spec=spec),mode,weight
def main(split,strict=False):
    assert split in ('hold','test')
    key=lambda a:testid(a) if split=='test' else a
    ref=key('E02')
    base,mode,wt=settings(ref,split)
    assert mode=='rule' and wt is None
    l,z=load(ref,split)
    checks=[];contrasts=[];weights=set()
    for group,ids in [('bc',['T01','T05','T06']),('direct',['U08','U18','U19']),('whole',['U15','M03','M06']),('long',['M07','M08','M09'])]:
        actual=list(map(key,ids))
        if not all((ROOT/'runs'/x/split/'verified.json').exists() for x in actual):
            assert not strict
            continue
        for i,x in enumerate(actual):
            cfg,m,w=settings(x,split)
            assert cfg==base and w and w not in weights and m==('teacher' if group=='bc' else 'dynamic')
            weights.add(w)
            li,v=load(x,split); aligned(l,li,True)
            checks.append(dict(arm=x,seed=[1729,2718,3141][i],split=split,reference=ref,mode=m,actor=w,
                gain=cfg['job']['sha256'],Delta=cfg['job']['refiner_sha256'],templates=cfg['spec']['templates_sha256'],
                spatial=cfg['spec']['world_weights_sha256'],equal_files=sum(t['sha']==u['sha'] for t,u in zip(z,v))))
        r=audit(actual,[ref]*3,split)
        contrasts.append(dict(route=group,**r))
        print(group,'vs',ref,'{diff:+.4f} [{lo:+.4f},{hi:+.4f}] both [{both_lo:+.4f},{both_hi:+.4f}]'.format(**r))
    save_csv(ROOT/('same_delta_'+split+'.csv'),contrasts)
    save_csv(ROOT/('same_delta_configs_'+split+'.csv'),checks)
if __name__=='__main__':main(sys.argv[1],'--strict' in sys.argv)
