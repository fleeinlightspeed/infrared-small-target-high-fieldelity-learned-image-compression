"""Audit supplementary paired tests. Does not read test pixels or fit thresholds."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_reduced import analyze, write
from analyze_reduced_coverage import target_coverage
from report_reduced import combine
from verify_reduced_followup import same


def compare(groups,ref,methods):
    rng = np.random.default_rng(1228)
    n = len(groups['L'])
    boot = rng.multinomial(n,np.ones(n)/n,size=5000)
    before = groups[ref]
    def metrics(group):
        rows = list(group.values())
        return dict(target=np.array([r['sse'] for r in rows]),
                    small=np.array([sum(o['sse']/o['area'] for o in r['objects'] if o['area']<=16)
                                    for r in rows]),ms=np.array([r['seconds']*1e3 for r in rows]),
                    calls=np.array([r['reconstructions'] for r in rows],float))
    ref_values = metrics(before)
    for k in methods:
        if k==ref:
            continue
        after = groups[k]
        assert list(before)==list(after)
        candidate = metrics(after)
        same_file = sum(before[n]['sha']==after[n]['sha'] for n in before)
        record = dict(method=k,reference=ref,same_file=same_file)
        for field,x in candidate.items():
            y = ref_values[field]
            if field=='calls' and not y.any():
                assert not x.any()
                continue
            def delta(a,b):
                if field in ('ms','calls'):
                    return 100*(1-a/b)
                return 10*np.log10(b/a)
            lo,hi = np.percentile(delta(boot@x,boot@y),[2.5,97.5])
            prefix = field+('_saved_pct' if field in ('ms','calls') else '_delta_dB')
            record.update({prefix:delta(x.sum(),y.sum()),prefix+'_lo95':lo,prefix+'_hi95':hi})
        yield record


def verify(folder,main,out,selection):
    meta = json.loads((folder/'config.json').read_text())
    names = meta['names']
    assert meta['split']=='test' and len(set(names))==len(names)==664 and meta['fast']
    table = combine([folder])
    audit = json.loads((folder/'audit.json').read_text())
    assert audit['methods']==list(table)
    assert len(table)*len(names)==audit['verified']
    assert audit['bytes']=={k:sum(t['size'] for t in g.values()) for k,g in table.items()}
    baseline = combine([main])
    assert names==list(baseline['L'])
    config = json.loads((selection/'selection.json').read_text())
    lock = config['manifest_sha256']
    manifest, = selection.glob('*664_reduced.json')
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==lock
    assert meta['jobs']==json.loads(manifest.read_text())
    report = dict(images=len(names),source_rows=hashlib.sha256((folder/'rows.json').read_bytes()).hexdigest(),
                  manifest=lock,files=audit['verified'])
    matches = Counter()
    for k in table.keys()&baseline.keys():
        for name in names:
            same(table[k][name],baseline[k][name])
            matches[k]+=1
    report['main_matches'] = dict(sorted(matches.items()))
    methods = list(table)[1:]
    if 'candidate' in config:
        assert config['run_test'] and config['development_images']==80
        assert methods==[config['reference'],config['candidate']]
        assert all(j['mode']=='zero' for j in meta['jobs'])
        assert all(t['reconstructions']==0 for g in table.values() for t in g.values())
        references = [config['reference']]
    else:
        assert config['development']==80
        assert matches==dict(L=664,R2=664,R4=664)
        references = ['R4','R2']
        schedules = {(24,):'S24_prune',(16,16):'R2_prune',(8,8,8,8):'R4_prune'}
        for job in meta['jobs']:
            if job['mode']=='blocks' and len(job['programs'])==1:
                schedules[tuple(job['programs'][0])] = job['name']
        assert set(schedules.values())<=set(table)|set(baseline)
        branches = {}
        for j in meta['jobs']:
            if j['mode']!='blocks':
                continue
            k = j['name']
            tiers = Counter()
            for n,r in table[k].items():
                b = table['L'][n]
                assert r['core_area']==r['predicted']==b['predicted']
                assert r['energy']==table['Measured3'][n]['energy']
                v = r['energy']/max(1,b['predicted'])**j['area_power']
                assert r['difficulty']==v
                spec = j['programs'][sum(v>=t for t in j['thresholds'])]
                assert spec==r['schedule'] and r['reconstructions']<=1+len(spec)
                assert (r['edits']==0 or r['measured_guard']) and r['edits']<=sum(spec)
                assert r['sse']+r['bg']<=1.01*(b['sse']+b['bg'])
                target = schedules[tuple(spec)]
                if target!=k:
                    same(r,(table if target in table else baseline)[target][n])
                tiers[target]+=1
            branches[k] = dict(sorted(tiers.items()))
        report['branches']=branches
    analyze(folder,out)
    write(out/'coverage.csv',list(target_coverage(table)))
    write(out/'comparisons.csv',[r for ref in references for r in compare(table,ref,methods)])
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('folder','main','out','selection'):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    verify(args.folder,args.main,args.out,args.selection)
