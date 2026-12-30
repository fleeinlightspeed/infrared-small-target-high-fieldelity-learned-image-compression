"""Declare the development comparison without the 1% full-image restriction."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def prepare(model,out):
    home=Path(__file__).parent
    base=json.loads((home/'follow664_reduced.json').read_text())
    gain=json.loads((home/'gain664_reduced.json').read_text())
    proxy=next(j for j in base if j['name']=='R2_proxy_joint')
    sources={'proxy':proxy,'latent':gain[0],'scaled':gain[1],
             'split':dict(predictor='reduced-1228tex/split/proxy.pt',sha256=sha256(model.read_bytes()).hexdigest())}
    joint={k:proxy[k] for k in ('refiner','refiner_sha256')}
    jobs=[]
    for policy in ('S24','R2','R4'):
        def append(tag,obs,**opts):
            jobs.append(dict(name=f'{policy}_roi_{tag}',mode='roi',observation=obs,policy=policy,**opts))
        append('ref','measured')
        append('one','initial')
        if policy=='R2':
            append('two','initial',refresh=[1])
        if policy=='R4':
            append('two','initial',refresh=[2])
            append('three','initial',refresh=[1,3])
            append('three_blocks','initial',refresh=[1,2],periods=[8,16,8])
            append('four','initial',refresh=[1,2,3])
            append('one_joint','initial',**joint)
            for tick in [1,3]:
                append(f'two_at{tick}','initial',refresh=[tick])
        for name,src in sources.items():
            terms={k:src[k] for k in ('predictor','sha256')}
            if policy!='S24':
                terms.update(joint)
            append('zero_'+name,'zero',**terms)
    out.write_text(json.dumps(jobs,indent=2)+'\n')
    print(len(jobs),'jobs',sha256(out.read_bytes()).hexdigest(),out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    prepare(a.model,a.out)
