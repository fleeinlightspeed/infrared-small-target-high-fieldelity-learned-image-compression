"""Select one supplementary zero-call model on 80 development images only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from report_reduced import combine, report


CONTROLS = ('R2_proxy_joint','R4_latent_joint')


def select(hold,val,out,*,variant='gain'):
    controls = CONTROLS if variant=='gain' else ('R4_latent_joint','R4_scaled_joint')
    metadata = []
    for folder,split,n in [(hold,'hold',64),(val,'val',16)]:
        info = json.loads((folder/'config.json').read_text())
        assert info['split']==split and len(info['names'])==n
        metadata.append(info)
    assert metadata[0]['jobs']==metadata[1]['jobs']
    assert not set(metadata[0]['names']) & set(metadata[1]['names'])
    records = combine([hold,val])
    methods = {j['name']:j for j in metadata[0]['jobs']}
    assert all(j['mode']=='zero' for j in methods.values())
    assert all(row['reconstructions']==0 for group in records.values() for row in group.values())
    assert all(len(g)==80 for g in records.values())
    total = {k:sum(r['sse'] for r in records[k].values()) for k in methods}
    ref = min(controls,key=total.get)
    chosen = min((k for k in methods if k not in controls),key=total.get)
    config = dict(development_images=80,reference=ref,candidate=chosen,target_sse=total,
                  improvement=total[ref]-total[chosen],run_test=total[chosen]<total[ref])
    report([hold,val],out/'development.csv')
    if config['run_test']:
        jobs = [methods[ref],methods[chosen]]
        data = (json.dumps(jobs,indent=2)+'\n').encode()
        (out/(variant+'664_reduced.json')).write_bytes(data)
        config.update(manifest_sha256=sha256(data).hexdigest())
    (out/'selection.json').write_text(json.dumps(config,indent=2))
    print(json.dumps(config,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('hold','val','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--variant',choices=('gain','split'),default='gain')
    a = p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    select(a.hold,a.val,a.out,variant=a.variant)
