"""After all decisions, decode each distinct file and remeasure both original guards."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from analyze_reduced import write
from report_reduced import combine


def digest(b):
    return sha256(b).hexdigest()


def load(folders):
    all_rows = {}
    locations = {}
    names = None
    sources = {}
    for folder in folders:
        cfg = json.loads((folder/'config.json').read_text())
        if names is None:
            names=cfg['names']
        assert cfg['split']=='test' and names==cfg['names'] and len(set(names))==664
        table=combine([folder])
        sources[folder.name]=digest((folder/'rows.json').read_bytes())
        for k,rows in table.items():
            if k in all_rows:
                for n,r in rows.items():
                    for field in ('sha','luma_sha','sse','bg','pred_sse','size','edits','reconstructions'):
                        assert r[field]==all_rows[k][n][field],(n,k,field)
                continue
            locations[k]=folder/'frames'
            all_rows[k]=rows
    return names,all_rows,locations,sources


def collect(names,table,locations,out,subset=None):
    from types import SimpleNamespace
    import torch
    from action_bank import regions
    from base import Images, Model
    from pack import Coder
    from search import luma
    from edit_world import weighted

    model,db=Model('L'),Images()
    coder=Coder(model)
    results=[]
    with torch.no_grad():
        for i,n in enumerate(names):
            if subset is not None and n not in subset:
                continue
            x,core,box=db.read([n])
            masks=regions(SimpleNamespace(core=core,box=box))
            cache={}
            for k,rows in table.items():
                r=rows[n]
                h=r['sha']
                if h in cache:
                    assert cache[h]==r['luma_sha']
                    continue
                raw=(locations[k]/f'{i:04d}_{k}.flx').read_bytes()
                assert raw[:4]==b'FLX1' and digest(raw)==h and len(raw)==r['size']
                q,z,rec,dy,idx=coder.decode(raw)
                assert dy==1 and idx==0
                seen=digest(luma(rec)[0].contiguous().cpu().numpy().tobytes())
                assert seen==r['luma_sha'],(n,k,h,seen)
                err=luma(rec)-luma(x)
                energy=(masks*err.square()[:,None]).sum((0,2,3))
                err64=luma(rec).double()-luma(x).double()
                precise=(masks*err64.square()[:,None]).sum((0,2,3)).tolist()
                assert abs(precise[0]-r['pred_sse'])<1e-5
                assert abs(precise[3]-r['sse']-r['bg'])<1e-5
                cache[h]=seen
                results.append(dict(name=n,source=k,sha=h,luma_sha=seen,core=precise[0],
                                  halo=precise[1],box=precise[2],full=precise[3],
                                  weighted_fp32=float(weighted(energy)),full_fp32=float(energy[3])))
            if i==0 or (i+1)%16==0 or i+1==len(names):
                print(i+1,'images,',len(results),'unique decoded files',flush=True)
    write(out/'energies.csv',results)


def check(names,table,energies,out):
    import csv
    with energies.open(encoding='utf-8-sig') as f:
        energy={}
        for row in csv.DictReader(f):
            key=row['name'],row['sha']
            assert key not in energy
            for col in ['core','halo','box','full','weighted_fp32','full_fp32']:
                row[col]=float(row[col])
                assert np.isfinite(row[col]) and row[col]>=0
            row['weighted']=.8*row['core']+.18*row['halo']+.02*row['box']
            assert np.isclose(row['weighted'],row['weighted_fp32'],rtol=2e-6)
            assert np.isclose(row['full'],row['full_fp32'],rtol=2e-6)
            energy[key]=row
    summary=[]
    incidents=[]
    for k,rows in table.items():
        invalid=roi=full=core=modified=real=violations=0
        guard_violations=0
        total=before=0.
        for n,r in rows.items():
            b=table['L'][n]
            e=energy[n,r['sha']]
            ref=energy[n,b['sha']]
            assert e['luma_sha']==r['luma_sha']
            assert abs(e['core']-r['pred_sse'])<1e-5
            assert abs(e['full']-r['sse']-r['bg'])<1e-5
            before+=ref['weighted']
            total+=e['weighted']
            if r['sha']==b['sha']:
                continue
            assert r['edits']>0 and r['reason']=='accepted'
            modified+=1
            verified=bool(r.get('measured_guard',k in ('S24','R2','R4')))
            real+=verified
            invalid_roi=e['weighted_fp32']>=ref['weighted_fp32']
            invalid_full=e['full_fp32']>float(np.float32(1.01)*np.float32(ref['full_fp32']))
            core+=int(e['core']>ref['core'])
            roi+=invalid_roi
            full+=invalid_full
            invalid+=invalid_full or invalid_roi
            mismatch=((e['weighted']>=ref['weighted'])!=invalid_roi or
                      (e['full']>1.01*ref['full'])!=invalid_full)
            violations+=int(mismatch)
            guard_violations+=int(verified and (invalid_roi or invalid_full))
            if invalid_roi or invalid_full or mismatch:
                incidents.append(dict(method=k,name=n,measured=int(verified),sha=r['sha'],
                       weighted_L=ref['weighted'],weighted=e['weighted'],full_ratio=e['full']/ref['full'],
                       roi_failed=int(invalid_roi),full_failed=int(invalid_full),precision_diff=int(mismatch)))
        assert not guard_violations,(k,guard_violations)
        summary.append(dict(method=k,images=len(names),changed=modified,checked=real,
                       unchecked=modified-real,roi_not_improved=roi,full_above_limit=full,
                       either_guard_failed=invalid,both_failed=roi+full-invalid,
                       checked_failures=guard_violations,precision_diff=violations,
                       core_worse=core,weighted_gain_dB=10*np.log10(before/total)))
    assert len(energy)==len({(n,r['sha']) for g in table.values() for n,r in g.items()})
    write(out/'summary.csv',summary)
    if incidents:
        write(out/'incidents.csv',incidents)
    return dict(images=len(names),methods=len(table),distinct=len(energy),incidents=len(incidents))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--energies',type=Path,help='Use an existing energy table instead of GPU decoding')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    n,t,f,s=load(a.folders)
    if a.energies is None:
        a.energies=a.out/'energies.csv'
        if a.energies.exists():
            raise FileExistsError(a.energies)
        collect(n,t,f,a.out)
    report=check(n,t,a.energies,a.out)
    report.update(sources=s,code=digest(Path(__file__).read_bytes()),energies=digest(a.energies.read_bytes()))
    (a.out/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
