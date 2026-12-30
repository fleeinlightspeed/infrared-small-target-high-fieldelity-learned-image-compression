"""Build the fixed zero, delayed and joint observation comparisons."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def build(weight):
    home=Path(__file__).parent
    f=home/'roi664_reduced.json'
    assert sha256(f.read_bytes()).hexdigest()=='30a96c3173a26754ab71fdf6e06c89a0aff6f06cc24703d39c50216376c53d8e'
    main={j['name']:j for j in json.loads(f.read_text())}
    controls={}
    jobs=[]
    for policy in ('S24','R2','R4'):
        stem=policy+'_roi_'
        zero,=[k for k in main if k.startswith(stem+'zero_')]
        key=stem+'zero_matched'
        jobs.append(dict(main[zero],name=key,predictor='reduced-1228tex/match/proxy.pt',
                         sha256=sha256(weight.read_bytes()).hexdigest()))
        controls[key]=zero
        if policy=='S24':
            continue
        initial=stem+('one' if policy=='R2' else 'one_joint')
        variants=[([8,24],1),([16,16],1)] if policy=='R2' else [
                  ([4,8,8,12],1),([8]*4,1),([12,8,8,4],1),([8]*4,2)]
        for lengths,tick in variants:
            key=stem+'delayed_'+str(sum(lengths[:tick]))
            jobs.append(dict(main[zero],name=key,observation='delayed',refresh=[tick],periods=lengths))
            controls[key]=initial
        if policy=='R4':
            for count in ('two','three'):
                ref=stem+count
                key=ref+'_joint'
                jobs.append(dict(main[ref],name=key,refiner=main[zero]['refiner'],
                                 refiner_sha256=main[zero]['refiner_sha256']))
                controls[key]=ref
    assert len(jobs)==len(controls)==11
    return jobs,controls,main


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    jobs,_,_=build(a.model)
    a.output.write_text(json.dumps(jobs,indent=2)+'\n')
    print(len(jobs),'jobs',sha256(a.output.read_bytes()).hexdigest(),a.output)
