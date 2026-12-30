"""Write the split-bias estimator comparisons and check dependencies."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def generate(weights,suite,out):
    controls=json.loads(suite.read_text())
    assert [j['name'] for j in controls]==['R4_latent_joint','R4_scaled_joint']
    model=weights/'proxy.pt'
    digest=sha256(model.read_bytes()).hexdigest()
    jobs=controls.copy()
    for policy in ('S24','R2','R4'):
        joint=policy!='S24'
        j=dict(policy=policy,name=policy+'_split'+('_joint' if joint else ''),mode='zero',
               predictor='reduced-1228tex/split/proxy.pt',sha256=digest)
        if joint:
            for name in ('refiner','refiner_sha256'):
                j[name]=controls[0][name]
        jobs.append(j)
    out.write_text(json.dumps(jobs,indent=2)+'\n')
    print(sha256(out.read_bytes()).hexdigest(),out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--suite',type=Path,default=Path(__file__).with_name('gain664_reduced.json'))
    a=p.parse_args()
    generate(a.weights,a.suite,a.out)
