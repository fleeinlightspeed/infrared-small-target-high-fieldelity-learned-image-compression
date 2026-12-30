"""Audit branch decisions, per-file safety, coverage and paired comparisons."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_reduced import analyze
from report_reduced import combine
from verify_reduced_exact import compare


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def same(x,y):
    for field in ('size','sha','edits','luma_sha','target','sse','bg','reconstructions','objects'):
        assert x[field]==y[field],(x['name'],x['method'],y['method'],field)


def verify(folder,original,output,*,expected=664):
    meta = json.loads((folder/'config.json').read_text())
    assert meta['split']=='test' and len(meta['names'])==len(set(meta['names']))==expected
    names = meta['names']
    table = combine([folder])
    old = combine([original])
    checks = compare(folder,original/'rows.json')
    for method in ('L','S24','R2','R4'):
        for n in names:
            same(table[method][n],old[method][n])
    analyze(folder,output)
    jobs = {j['name']:j for j in meta['jobs']}
    tracked,routes,counts = [],[],[]
    selected = {}
    route_matches = 0
    deviations = {}
    for key,job in jobs.items():
        histogram = Counter()
        coverage = Counter()
        minimum = float('inf')
        for name in names:
            b = table['L'][name]
            r = table[key][name]
            frac = (r['bg']+r['sse'])/(b['bg']+b['sse'])
            changed = r['sha']!=b['sha']
            assert changed==(r['reason']=='accepted')
            if job['mode']=='zero':
                assert r['reconstructions']==0
            if job['mode'] in ('endpoints','route','prune') and 'skip_below' not in job:
                assert frac<=1.01
                assert not changed or r['measured_guard']
            histogram[r['reconstructions']] += 1
            coverage['changed'] += int(changed)
            coverage['gt_improved'] += r['sse']<b['sse']
            coverage['gt_worse'] += r['sse']>b['sse']
            coverage['exceed'] += frac>1.01
            coverage['verified_changes'] += int(changed and
                                                (job['mode']=='original' or r.get('measured_guard',False)))
            if job['mode']=='route':
                cuts = job['thresholds']
                score = r['difficulty']
                minimum = min(minimum,*(abs(score/t-1.) for t in cuts))
                branch = job['branches'][sum(score>=t for t in cuts)]
                ref = branch if branch=='L' else branch+'_prune'
                assert r['route']==branch
                same(table[ref][name],r)
                route_matches += 1
                coverage[branch] += 1
                processed = branch!='L'
                coverage['selected_sse'] += b['sse']*processed
                coverage['selected_targets'] += len(b['objects'])*processed
                routes.append(dict(name=name,method=key,difficulty=score,selected=branch,
                                   calls=r['reconstructions'],changed=int(changed),
                                   file_sha256=r['sha'],matches=ref))
            if 'skip_below' in job:
                eligible = 'estimated_change' in r
                if eligible:
                    score = r['estimated_change']+r['estimated_variance']
                    skip = score < job['skip_below']
                    assert not skip or not r['measured_guard']
                    assert skip or r['measured_guard'] or r['reason']=='bytes'
                    coverage['eligible'] += 1
                    coverage['skipped'] += int(skip)
                    coverage['skipped_accepted'] += int(skip and changed)
                    coverage['skipped_violations'] += int(skip and frac>1.01)
                    tracked.append(dict(method=key,name=name,estimate=r['estimated_change'],
                                        variance=r['estimated_variance'],score=score,
                                        threshold=job['skip_below'],skipped=int(skip),
                                        accepted=int(changed),sent_full_ratio=frac,
                                        sent_above_limit=int(frac>1.01)))
        counts.append(dict(method=key,**{f'calls_{i}':histogram[i] for i in range(6)},
                    calls=sum(c*n for c,n in histogram.items()),
                    changed=coverage['changed'],unchanged=len(names)-coverage['changed'],
                    gt_improved=coverage['gt_improved'],gt_worse=coverage['gt_worse'],
                    exceeded=coverage['exceed'],eligible=coverage['eligible'],
                    skipped=coverage['skipped'],skipped_accepted=coverage['skipped_accepted'],
                    skipped_exceeded=coverage['skipped_violations'],
                    changes_with_terminal_measurement=coverage['verified_changes']))
        if job['mode']=='route':
            total_sse = sum(b['sse'] for b in table['L'].values())
            total_targets = sum(len(b['objects']) for b in table['L'].values())
            selected[key] = dict(**{k:coverage[k] for k in ('L','S24','R2','R4')},
                min_relative_distance_to_threshold=minimum,
                processed_targets=coverage['selected_targets'],targets=total_targets,
                processed_target_fraction=coverage['selected_targets']/total_targets,
                processed_L_target_sse_fraction=coverage['selected_sse']/total_sse)
        if 'skip_below' in job:
            assert coverage['skipped_violations']==coverage['exceed']
            ref = key.removesuffix('_select')
            if ref in table:
                equal = [(table[ref][n]['sha']==table[key][n]['sha']) for n in names]
                deviations[key] = dict(strict=ref,changed_files=len(names)-sum(equal),
                    skipped_over_strict=sum(table[ref][n]['reconstructions']-
                                            table[key][n]['reconstructions'] for n in names))
    assert route_matches==len(routes)
    write(output/'counts.csv',counts)
    write(output/'selected.csv',routes)
    write(output/'skip.csv',tracked)
    checks.update(routes=selected,route_packet_matches=route_matches,conditional=deviations,
                  row_count=sum(len(g) for g in table.values()),
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (output/'verification.json').write_text(json.dumps(checks,indent=2))
    comparisons(table,old,names,output)
    print('Matched routed files',route_matches,'and reference/shortcut files',checks['checked'])


def comparisons(table,old,names,output):
    rng = np.random.default_rng(1228)
    n = len(names)
    boot = rng.multinomial(n,np.ones(n)/n,size=5000)
    pairs = [('R4_joint_endpoints_13','R4_endpoints_13'),('R4_latent_joint','R4_proxy'),
             ('R2_proxy_joint','R2_proxy'),('R4_joint_endpoints_13_select','R4_joint_endpoints_13'),
             ('Route25','S24'),('Route50','S24'),('Route75','S24'),('RouteAll','R2'),
             ('RouteAll','R4'),('R4_joint_endpoints_select','S24')]
    pairs += [(k,k.split('_')[0]) for k in table
              if '_' in k and k.split('_')[0] in ('S24','R2','R4')]
    pairs += [('S24_joint_endpoints_select','S24_initial'),('R2_joint_endpoints_1_select','R2_initial_1'),
              ('R4_joint_endpoints_13_select','R4_initial_13')]
    result = []
    for k,ref in pairs:
        new = table[k]
        other = table[ref] if ref in table else old[ref]
        def vectors(field):
            return [np.array([g[n][field] for n in names],float) for g in (new,other)]
        def interval(f,x,y):
            return [float(f(x.mean(),y.mean())),*map(float,np.percentile(f(boot@x,boot@y),[2.5,97.5]))]
        ratio = lambda x,y: 100*(1.-x/y)
        psnr = lambda x,y:10*np.log10(y/x)
        d,lo,hi = interval(psnr,*vectors('sse'))
        call = vectors('reconstructions')
        saved = interval(ratio,*call) if np.all(call[1]>0) else [None]*3
        speed = interval(ratio,*vectors('seconds')) if ref in table else [None]*3
        violation = lambda row,b: int(row['bg']+row['sse']>1.01*(b['bg']+b['sse']))
        flags = [[violation(g[n],table['L'][n]) for n in names] for g in (new,other)]
        result.append(dict(method=k,reference=ref,same_run=int(ref in table),target_delta=d,
            delta_lo95=lo,delta_hi95=hi,fewer_calls_pct=saved[0],calls_lo95=saved[1],
            calls_hi95=saved[2],faster_pct=speed[0],faster_lo95=speed[1],faster_hi95=speed[2],
            errors=sum(flags[0]),errors_ref=sum(flags[1]),
            removed=sum(a==0 and b==1 for a,b in zip(*flags)),
            added=sum(a==1 and b==0 for a,b in zip(*flags)),
            same_file=sum(new[n]['sha']==other[n]['sha'] for n in names)))
    write(output/'comparisons.csv',result)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','original','output'):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    verify(a.folder,a.original,a.output)
