"""Audit file lengths, frame hashes and archived reference outputs without loading models."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def audit(folder,reference):
    meta = json.loads((folder/'config.json').read_text())
    names = meta['names']
    jobs = meta['jobs']
    methods = ['L']+[j['name'] for j in jobs]
    files = folder/'frames'
    saved = json.loads((folder/'rows.json').read_text())
    historical = {}
    if reference:
        for row in json.loads(reference.read_text()):
            if row['method'] in ('L','S24','R2','R4'):
                historical[row['name'],row['method']] = row
    compared = Counter()
    totals = Counter()
    outputs = 0
    summaries = json.loads((folder/'summary.json').read_text())
    for i,name in enumerate(names):
        group = json.loads((files/f'{i:04d}.json').read_text())
        assert [r['method'] for r in group]==methods
        assert group==saved[i*len(methods):(i+1)*len(methods)]
        for r in group:
            k = r['method']
            assert name==r['name']
            packet = (files/f'{i:04d}_{k}.flx').read_bytes()
            assert packet[:4]==b'FLX1' and len(packet)==r['size']<=group[0]['size']
            assert hashlib.sha256(packet).hexdigest()==r['sha']
            assert sum(item['area'] for item in r['objects'])==r['target']
            assert abs(sum(item['sse'] for item in r['objects'])-r['sse'])<1.e-5
            if r['reason']!='accepted':
                assert r['sha']==group[0]['sha'] and r['edits']==0
            if reference and k in ('L','S24','R2','R4'):
                prev = historical[name,k]
                for f in ('sha','luma_sha','size','sse','bg','target','edits'):
                    assert r[f]==prev[f], (name,k,f)
                compared[k]+=1
            totals[k]+=len(packet)
            outputs+=1
    assert outputs==len(saved)==len(methods)*len(names)
    assert totals=={k:summaries[k]['bytes'] for k in methods}
    return dict(images=len(names),methods=methods,verified=outputs,bytes=totals,
                reference_matches=compared,
                reference_rows_sha256=hashlib.sha256(reference.read_bytes()).hexdigest() if reference else None)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--reference',type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.folder,a.reference),indent=2))
