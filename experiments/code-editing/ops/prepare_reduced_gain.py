"""Write a reproducible development suite with digests from completed checkpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def prepare(suite,weights,out,root):
    jobs = json.loads(suite.read_text())
    controls = [j for j in jobs if j['name'] in ('R2_proxy_joint','R4_latent_joint')]
    assert len(controls)==2
    ref = controls[0]
    variants = []
    for filename,version,options in [
        ('proxy.pt','gain',[('S24',False),('R2',False),('R4',False),('R2',True),('R4',True)]),
        ('scaled.pt','scaled',[('R2',True),('R4',True)])]:
        digest = sha256((weights/filename).read_bytes()).hexdigest()
        for policy,joint in options:
            name = f'{policy}_{version}'+('_joint' if joint else '')
            job = dict(name=name,mode='zero',policy=policy,predictor=str(root/filename),sha256=digest)
            if joint:
                job.update(refiner=ref['refiner'],refiner_sha256=ref['refiner_sha256'])
            variants.append(job)
    out.write_text(json.dumps(controls+variants,indent=2)+'\n')
    print(sha256(out.read_bytes()).hexdigest(),out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--suite',type=Path,default=Path(__file__).with_name('follow664_reduced.json'))
    p.add_argument('--root',type=Path,default=Path('reduced-1228tex/gain'))
    a=p.parse_args()
    prepare(a.suite,a.weights,a.out,a.root)
