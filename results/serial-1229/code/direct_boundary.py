"""Source/weight audit and exploratory 64-image check of removing the inherited Delta."""
from report import ROOT,read,save_csv
from confirm_multi import audit
from check_legacy import hashfile

def entry(k):
    base=ROOT/'runs'/k
    data=read(base/'hold/config.json')
    job,=data['jobs']
    job.pop('name')
    actor,=[v for v in data['config'] if v['name']==job['policy']=='R4']
    return actor,job
def verify():
    src=ROOT/'assets/upstream/source'
    a,j=entry('E00')
    cfg=read(ROOT/'assets/upstream/reduced-1228tex/delta/fit.json')
    assert cfg['config']==hashfile(src/'compact.json') and cfg['code']==hashfile(src/'ops/fit_reduced_delta.py')
    old,=[r for r in read(src/'compact.json') if r['name']=='R4']
    assert old==a
    print('original R4',old['weights_sha256'][:12],'Delta',j['refiner_sha256'][:12])
    x=['X01','X02','X03'];m=['M07','M08','M09']
    seeds=[1729,2718,3141]
    done=0
    for one,ref,seed in zip(x,m,seeds):
        folder=ROOT/'runs'/ref/'fit'
        cfg=read(folder/'config.json')['args']
        assert cfg['seed']==seed and cfg['teacher'] is None and cfg['start']=='scratch' and cfg['init'] is None
        action,job=entry(ref)
        assert action['weights_sha256']==hashfile(folder/'final.pt') and action['weights_sha256']!=a['weights_sha256']
        assert job==j
        if not (ROOT/'runs'/one/'hold/verified.json').exists():continue
        alt,just=entry(one)
        assert alt==action
        assert just=={k:v for k,v in j.items() if k not in ('refiner','refiner_sha256')}
        q=read(ROOT/'runs'/one/'hold/verified.json')['metrics']
        assert q['parent']==ref and q['oversize']==q['max_synth']==0 and q['n']==64
        print(one,ref,seed,action['weights_sha256'][:10],'verified')
        done+=1
    if done==3:
        results=[audit(x,vs,'hold') for vs in (m,['E00']*3,['E03']*3)]
        save_csv(ROOT/'direct_boundary.csv',results)
        for v in results:print('{arms} {gain:+.4f} vs {reference}: {diff:+.4f} [{lo:+.4f},{hi:+.4f}] both [{both_lo:+.4f},{both_hi:+.4f}]'.format(**v))
if __name__=='__main__':verify()

