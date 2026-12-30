"""Audit private FLX1 frames against public per-image records on the original host."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(folder,prior=None):
    meta=json.loads((folder/'config.json').read_text())
    saved=json.loads((folder/'rows.json').read_text())
    keys=['L']+[j['name'] for j in meta['jobs']]
    if prior:
        anchors={}
        for tag,key,label in [('stable664','R4_stable_zero','A0'),('roi664','R4_roi_one_joint','B0'),
                              ('roi664','L','L')]:
            for r in json.loads((prior/tag/'rows.json').read_text()):
                if r['method']==key:
                    anchors[label,r['name']]=r
    counts=Counter()
    total=Counter()
    differences=[]
    for i,name in enumerate(meta['names']):
        rows=json.loads((folder/'frames'/f'{i:04d}.json').read_text())
        assert rows==saved[i*len(keys):(i+1)*len(keys)]
        assert [r['method'] for r in rows]==keys
        for row in rows:
            k=row['method']
            packet=(folder/'frames'/f'{i:04d}_{k}.flx').read_bytes()
            assert row['name']==name and packet.startswith(b'FLX1')
            assert digest(packet)==row['sha'] and len(packet)==row['size']<=rows[0]['size']
            assert (row['reason']=='accepted')==(row['edits']>0)==(row['sha']!=rows[0]['sha'])
            if prior and (k,name) in anchors:
                a=anchors[k,name]
                if a['sha']==row['sha']:
                    assert a['luma_sha']==row['luma_sha'] and a['size']==row['size'] and a['sse']==row['sse']
                    counts[k]+=1
                else:
                    differences.append(dict(method=k,name=name,old=a['sha'],new=row['sha'],
                            old_edits=a['edits'],edits=row['edits'],old_sse=a['sse'],sse=row['sse']))
            total[k]+=len(packet)
    stats=json.loads((folder/'summary.json').read_text())
    assert len(saved)==len(meta['names'])*len(keys)
    assert total=={name:r['bytes'] for name,r in stats.items()}
    if prior:
        assert counts['L']==664
    out=dict(files=len(saved),manifest=meta['manifest'],matched=dict(counts),bytes=dict(total),
             differences=differences,above_L=0,rows=digest((folder/'rows.json').read_bytes()))
    (folder/'audit.json').write_text(json.dumps(out,indent=2))
    print('Audit:',len(saved),'files, matches',dict(counts),'disagreements',len(differences))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--prior',type=Path)
    a=p.parse_args()
    run(a.folder,a.prior)
