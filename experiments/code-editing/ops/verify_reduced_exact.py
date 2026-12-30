"""Verify the same-file shortcuts against the already decoded frozen references."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def compare(folder,reference):
    rows = json.loads((folder/'rows.json').read_text())
    refs = {(r['method'],r['name']):r for r in json.loads(reference.read_text())}
    names = json.loads((folder/'config.json').read_text())['names']
    checks = {}
    for method in ('L','S24','R2','R4'):
        key = method if method=='L' else method+'_prune'
        group = [r for r in rows if r['method']==key]
        assert [r['name'] for r in group]==names
        counts = Counter()
        for r in group:
            ref = refs[method,r['name']]
            for field in ('size','sha','edits','luma_sha','target','sse','bg','predicted','pred_sse','objects'):
                assert r[field]==ref[field], (r['name'],key,field)
            before,after = ref['reconstructions'],r['reconstructions']
            reason = r.get('shortcut','none')
            assert before-after==int(reason!='none'), (key,r['name'],before,after,reason)
            if r['reason']=='accepted':
                assert r['measured_guard']
            counts[reason]+=1
            counts['calls_before']+=before
            counts['calls_after']+=after
        checks[method]=dict(files=len(group),**counts)
    return dict(checked=sum(r['files'] for r in checks.values()),results=checks,
                reference_sha256=sha256(reference.read_bytes()).hexdigest(),
                evaluated_sha256=sha256((folder/'rows.json').read_bytes()).hexdigest())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('reference',type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.folder,args.reference),indent=2))
