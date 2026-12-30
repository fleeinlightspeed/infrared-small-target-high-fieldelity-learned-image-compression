"""Re-evaluate detector masks for S24 files changed by the old conditional shortcut."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from analyze_reduced import write
from audit_reduced_guards import collect,load


def run(folder,out,energies=None):
    out.mkdir(parents=True,exist_ok=True)
    names,table,locations,sources=load([folder])
    method='S24_joint_endpoints_select'
    selected={k:table[k] for k in ['L','S24',method]}
    changed=[n for n in names if table['S24'][n]['sha']!=table[method][n]['sha']]
    assert len(changed)==5
    if energies is None:
        energies=out/'energies.csv'
        if energies.exists():
            raise FileExistsError(energies)
        collect(names,selected,locations,out,changed)
    with energies.open(encoding='utf-8-sig') as f:
        values={(r['name'],r['sha']):r for r in csv.DictReader(f)}
    assert set(values)=={(n,g[n]['sha']) for g in selected.values() for n in changed}
    differences=[]
    for n in changed:
        row=dict(name=n)
        for label,k in [('base','L'),('original','S24'),('conditional',method)]:
            r=selected[k][n]
            t=values[n,r['sha']]
            assert t['luma_sha']==r['luma_sha']
            assert abs(float(t['core'])-r['pred_sse'])<1e-5
            row[label+'_roi']=float(t['weighted_fp32'])
            row[label+'_gt']=r['sse']
            row[label+'_reason']=r['reason']
        row['roi_worse']=int(row['conditional_roi']>row['base_roi'])
        row['gt_worse']=int(row['conditional_gt']>row['base_gt'])
        differences.append(row)
    write(out/'differences.csv',differences)
    summary=dict(checked=len(values),changed=len(changed),roi_worse=sum(r['roi_worse'] for r in differences),
                 gt_worse=sum(r['gt_worse'] for r in differences),sources=sources,
                 energies=sha256(energies.read_bytes()).hexdigest())
    (out/'verification.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--energies',type=Path)
    args=p.parse_args()
    run(args.folder,args.out,args.energies)
