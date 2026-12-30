"""Factorial mechanism check using common signals, image order and bootstrap draws."""
import itertools,math
from report import read,save_csv,ROOT
from factors import contrast
def run():
    levels=list(itertools.product((1,-1),repeat=3))
    columns=['point','actor','delta']
    keys=['E00','E03','E02','E04','W01','W06','W07','W04']
    master=read(ROOT/'runs/E00/hold/config.json')
    ref=master['jobs'][0]
    standard=next(x for x in master['config'] if x['name']=='R4')
    for k,(p,a,d) in zip(keys,levels):
        base=ROOT/'runs'/k
        cfg=read(base/'hold/config.json')
        job=cfg['jobs'][0]
        actor=next(t for t in cfg['config'] if t['name']=='R4')
        assert all(actor[x]==standard[x] for x in ('templates_sha256','world_weights_sha256'))
        assert actor['config']['mode']==('dynamic' if a>0 else 'rule')
        assert (a<0 and 'weights' not in actor) or actor['weights_sha256']==standard['weights_sha256']
        assert all(job[x]==ref[x] for x in ('policy','stable_ties','observation','sha256'))
        assert (d<0 and 'refiner' not in job) or (d>0 and job['refiner_sha256']==ref['refiner_sha256'])
        if k!='E00':
            assert read(base/'condition.json')['world']==('spatial' if p>0 else 'no_point')
    rows=[]
    for order in range(1,4):
        for subset in itertools.combinations(range(3),order):
            label='×'.join(columns[j] for j in subset)
            weights={k:math.prod(level[j] for j in subset)/2**(3-order) for k,level in zip(keys,levels)}
            row=dict(contrast=label,**contrast(weights))
            rows.append(row)
            print(label,'{value:+.4f} [{lo:+.4f},{hi:+.4f}]'.format(**row))
    save_csv(ROOT/'factor_spatial.csv',rows)
if __name__=='__main__':run()
