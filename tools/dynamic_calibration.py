"""Audit diagnostic experiments from raw experiment logs and the 663 training names."""
import argparse
import csv
import json
from pathlib import Path

from verify_overnight import RESULTS, load, sha, write_table


def audit(root,out):
    out.mkdir(exist_ok=True,parents=True)
    work = root/'dynamic-1227'
    groups = load(RESULTS/'seq32/split.json')
    hold = groups['train'][583:]
    fit = groups['train'][:583]
    dev = groups['val']+hold
    coverage = load(work/'coverage/summary.json')
    assert sha((work/'diagnose/overlap.json').read_bytes())==coverage['sha256_reference']
    overlap = {r['name']:r['log'] for r in load(work/'diagnose/overlap.json') if r['method']=='R4l'}
    expected = {k:[a for a in v if a['transmitted'] and a['segment']>1] for k,v in overlap.items()}
    assert list(expected)==dev
    summary = []
    for key,(hits,total) in coverage['counts'].items():
        rows = [row for row in coverage['rows'] if row['key']==key]
        assert [r['name'] for r in rows]==dev
        assert all(0<=r['hits']<=r['total']==len(expected[r['name']]) for r in rows)
        assert sum(r['hits'] for r in rows)==hits and sum(r['total'] for r in rows)==total
        if rows[0]['extension']=='none':
            assert all(r['hits']==sum(x['same_sign'] for x in expected[r['name']]) for r in rows)
        summary.append(dict(key=key,extension=rows[0]['extension'],extra=rows[0]['extra'],ridge=rows[0]['ridge'],
                            hits=hits,total=total,recall=hits/total))
    write_table(out/'proposals.csv',summary)
    write_table(out/'by_image.csv',coverage['rows'])
    methods = []
    for job in ('screen2','sinspect'):
        d = work/job
        meta = load(d/'options.json')
        assert meta['names']==hold and meta['args']['steps']==24
        rows = list(csv.DictReader((d/'estimates.csv').open()))
        for r in rows:
            assert sha((work/r['policy']/'grpo_best.pt').read_bytes())==r['sha']
            previous = [x for x in methods if x['source']==r['source'] and x['policy']==r['policy']]
            if previous:
                assert previous==[r]
            else:
                methods.append(r)
    write_table(out/'component_replacement.csv',methods)
    report = load(work/'ridge/report.json')
    assert sha((work/'ridge/map.pt').read_bytes())==report['weights']
    assert sha((root/'overnight-1227/impulse/impulses16.pt').read_bytes())==report['prior']
    assert sha((work/'derivatives/hashes.json').read_bytes())==report['data']
    hashes = load(work/'mixed/info.json')
    assert hashes['prior']==report['prior'] and hashes['alternative']==report['weights']
    assert sha((work/'mixed/mixed.pt').read_bytes())==hashes['combined']
    (out/'gradient_fit.json').write_text(json.dumps(dict(fit=report,combined=hashes),indent=1))
    metrics,results = [],{}
    for kind in ('world','spatial','spatial128'):
        d = work/kind
        meta = load(d/'config.json')
        assert meta.pop('fit')==fit and meta.pop('hold')==hold
        logs = [json.loads(s) for s in (d/'metrics.jsonl').read_text().splitlines()]
        assert [r['epoch'] for r in logs]==list(range(meta['args']['epochs']+1))
        best = min(logs[1:],key=lambda r:r['hold'][0])
        assert best['best']
        weight = sha((d/'world.pt').read_bytes())
        assert (work/(kind+'.log')).read_text().strip().endswith(weight)
        if kind.startswith('spatial'):
            for path,h in meta['hashes'].items():
                path = Path(path)
                if path.as_posix()=='large/split.json':
                    assert sha((RESULTS/'seq32/split.json').read_bytes())==h
                elif path.as_posix()=='inputs/test.txt':
                    assert sha((RESULTS.parent/'experiments/code-editing'/path).read_bytes())==h
                else:
                    assert sha((root/path).read_bytes())==h
        results[kind] = dict(info=meta,model_sha256=weight,best_epoch=best['epoch'],
                             log_sha256=sha((d/'metrics.jsonl').read_bytes()))
        for r in logs:
            fields = dict(zip(meta['metrics'],r['hold'],strict=True))
            metrics.append(dict(model=kind,epoch=r['epoch'],chosen=r is best,seconds=r['seconds'],**fields))
    write_table(out/'curves.csv',metrics)
    (out/'models.json').write_text(json.dumps(results,indent=1))
    print('Verified',len(dev),'proposal rows per method,',len(methods),'component checks and',len(metrics),'epochs and initializations')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    audit(a.root,a.out)
