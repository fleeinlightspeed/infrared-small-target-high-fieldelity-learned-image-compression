"""Audit empirical terminal shortcuts against the same-run originals and exact pruning."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from analyze_reduced import analyze,write
from analyze_reduced_coverage import target_coverage
from report_reduced import combine
from verify_reduced_extra import compare
from verify_reduced_followup import same


def verify(folder,main,choice,out):
    config=json.loads((folder/'config.json').read_text())
    selection=json.loads((choice/'selection.json').read_text())
    manifest=choice/'margin664_reduced.json'
    assert selection['manifest_sha256']==sha256(manifest.read_bytes()).hexdigest()
    assert config['jobs']==json.loads(manifest.read_text()) and config['fast']
    assert config['split']=='test' and len(config['names'])==664
    table=combine([folder])
    prev=combine([main])
    audit=json.loads((folder/'audit.json').read_text())
    assert audit['verified']==len(table)*len(config['names'])
    assert list(table['L'])==list(prev['L'])
    for method in ('L','S24','R2','R4'):
        for name,r in table[method].items():
            same(r,prev[method][name])
    checks=[]
    records=[]
    comparisons=[]
    for j in config['jobs']:
        if j['mode']=='original':
            continue
        assert j['mode']=='margin' and j['minimum']==selection['minimum']
        method=j['name']
        policy=j['policy']
        c=Counter()
        for name,r in table[method].items():
            reference=table[policy][name]
            exact=prev[policy+'_prune'][name]
            base=table['L'][name]
            diff=reference['sha']!=r['sha']
            skipped=r['shortcut']=='margin'
            scored='roi_margin' in r
            assert skipped==(scored and min(r['roi_margin'],r['full_margin'])>j['minimum'])
            assert exact['reconstructions']-r['reconstructions']==int(skipped)
            assert reference['reconstructions']-r['reconstructions']==int(r['shortcut']!='none')
            if not skipped:
                same(r,exact)
            else:
                assert not r['measured_guard'] and 'terminal_actual' not in r
                assert r['reason'] in ('accepted','bytes')
            if not diff:
                for field in ('sha','luma_sha','target','sse','bg','size','edits','objects'):
                    assert r[field]==reference[field]
            assert not diff or skipped
            c[r['shortcut']]+=1
            c['changed_vs_original']+=int(diff)
            c['scored']+=int(scored)
            c['measured']+=int(r['reason']=='accepted' and r['measured_guard'])
            c['predicted']+=int(r['reason']=='accepted' and skipped)
            c['calls']+=r['reconstructions']
            c['base_calls']+=reference['reconstructions']
            c['above_limit']+=int(r['sse']+r['bg']>1.01*(base['sse']+base['bg']))
            c['gt_worse']+=int(r['sse']>base['sse'])
            records.append(dict(method=method,name=name,shortcut=r['shortcut'],
                                 calls=r['reconstructions'],calls_ref=reference['reconstructions'],
                                 roi_margin=r.get('roi_margin'),full_margin=r.get('full_margin'),
                                 minimum=j['minimum'],measured_winner=r.get('terminal_would_win'),
                                 changed=int(diff),gt_sse_delta=r['sse']-reference['sse'],
                                 sha256=r['sha'],reference_sha256=reference['sha']))
        fields=['base_calls','calls','reserve','bytes','scored','margin','changed_vs_original',
                'measured','predicted','above_limit','gt_worse']
        checks.append(dict(method=method,**{k:c[k] for k in fields}))
        comparisons.extend(compare(table,policy,[method]))
    analyze(folder,out)
    write(out/'coverage.csv',list(target_coverage(table)))
    write(out/'comparisons.csv',comparisons)
    write(out/'shortcuts.csv',checks)
    write(out/'decisions.csv',records)
    report = dict(source_rows=sha256((folder/'rows.json').read_bytes()).hexdigest(),
                  manifest=selection['manifest_sha256'],files=audit['verified'],
                  reference_matches=len(table['L'])*4,results=checks)
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','main','choice','out'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    verify(args.folder,args.main,args.choice,args.out)
