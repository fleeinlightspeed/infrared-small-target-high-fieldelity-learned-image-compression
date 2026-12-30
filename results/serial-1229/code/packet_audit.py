"""Authenticate every Saturday replay from the stored packet, independent of GPU code."""
from pathlib import Path
from report import ROOT,save_csv
import hashlib,csv,json

def inspect(path):
    with path.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    method=rows[0].get('label',rows[0].get('method'))
    packets=path.parent/'packets'
    assert len(rows)==(32 if method.startswith('T') and method!='Three' else 664)
    assert len({r['name'] for r in rows})==len(rows)==len(list(packets.glob('*.pkt')))
    baseline='L' if len(rows)==32 else 'A'
    total=0
    for j,r in enumerate(rows):
        assert r.get('label',r.get('method'))==method
        b=(packets/('%04d.pkt'%j)).read_bytes()
        assert len(b)==int(r['bytes']) and hashlib.sha256(b).hexdigest()==r['sha']
        assert len(r['luma_sha'])==64
        total+=len(b)
    return dict(arm=path.parent.name,method=method,base=baseline,packets=len(rows),bytes=total,
                revision=hashlib.sha256(path.read_bytes()).hexdigest())
def run():
    items=[]
    for src in sorted((ROOT/'runs').glob('SA*/source.sha256')):
        for row in src.read_text().splitlines():
            sig,name=row.split()
            a=ROOT/'assets/saturday'/name
            assert a.is_file() and hashlib.sha256(a.read_bytes()).hexdigest()==sig,(src,name)
    for fit in sorted((ROOT/'runs').glob('SA*/status')):
        if int(fit.read_text()):continue
        for f in ('labels.csv','side.csv'):
            path=fit.parent/f
            if path.exists():items.append(inspect(path))
    interrupted=ROOT/'runs/SA05/packets'
    recovery=ROOT/'runs/SA05R/packets'
    if recovery.exists():
        initial=sorted(interrupted.glob('*.pkt'))
        assert len(initial)==32 and all(f.read_bytes()==(recovery/f.name).read_bytes() for f in initial)
        print('first 32 SA05R packets verified against interrupted SA05')
    save_csv(ROOT/'saturday_packets.csv',items)
    counts=dict(methods=len(items),files=sum(r['packets'] for r in items),bytes=sum(r['bytes'] for r in items))
    (ROOT/'saturday_packets.json').write_text(json.dumps(counts,indent=1)+'\n')
    print(counts)
if __name__=='__main__': run()
