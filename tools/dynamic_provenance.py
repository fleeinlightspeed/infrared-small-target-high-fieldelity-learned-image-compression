"""Cross-check archived source snapshots with digests recorded by individual programs.

A match means that a single snapshot contains every file the program recorded.
Several snapshots may match for runs that import the same unchanged sources.
"""
from pathlib import Path
import argparse
import tarfile

from audit_dynamic_training import DEFAULT
from verify_overnight import RESULTS, load, sha, write_table


RUNS = ['wide','rate','terminaldata','derivatives','maps','world','spatial','spatial128',*DEFAULT]


def snapshot(path):
    # No extraction. Only Python programs and JSON configurations are expected.
    entries = set()
    with tarfile.open(path, 'r:gz') as bundle:
        for f in bundle:
            key = Path(f.name)
            assert not key.is_absolute() and '..' not in key.parts
            if f.isdir():
                continue
            assert f.isfile() and key.suffix in ('.py','.json') and f.size <= 2**22
            entries.add((key.name, sha(bundle.extractfile(f).read())))
    return entries


def record(evidence, versions, root, out):
    material, index = {}, []
    for p in sorted(versions.glob('v[0-9][0-9].tgz')):
        files = snapshot(p)
        py = sum(name.endswith('.py') for name,_ in files)
        assert py > 10
        material[p.stem] = files
        index.append(dict(snapshot=p.name,sha256=sha(p.read_bytes()),python=py,configs=len(files)-py))
    assert set(material) >= {f'v{i:02d}' for i in range(1,35)}
    matches = []
    def check(kind, key, sources):
        want = set(sources.items())
        assert want and all(len(h) == 64 and n.endswith('.py') for n,h in want)
        selected = [k for k,v in material.items() if want <= v]
        assert selected, (kind, key)
        matches.append(dict(kind=kind,run=key,files=len(want),compatible=' '.join(selected)))
    work = evidence/'dynamic-1227'
    for name in RUNS:
        check('training', name, load(work/name/'config.json')['source'])
    check('training', 'head', load(work/'head/summary.json')['source'])
    check('diagnostic', 'ridge', {'fit_derivatives.py':load(work/'ridge/report.json')['script']})
    for name in ('sinspect','screen2'):
        check('diagnostic', name, {'screen_world.py':load(work/name/'options.json')['sha']})
    count = 0
    for p in sorted(root.glob('*/audit.json')):
        audit = load(p)
        check('evaluation', p.parent.name, audit['source'])
        if any(k in ['test','IRSTD-1K','SIRST'] for k in audit['splits']):
            assert audit['source'] == load(root/'sources.json')
            assert audit['config'] == load(root/('frozen.json' if p.parent.name == 'test' else 'compact.json'))
        count += audit['frames']
    for name in ('edges','seam'):
        if (work/name/'info.json').exists():
            check('diagnostic',name,load(work/name/'info.json')['source'])
    for name in ('transformsmoke','transform'):
        if (work/name/'source.json').exists():
            check('engineering',name,load(work/name/'source.json')['source'])
    for key in ('endpointdata','endpointverify'):
        if (work/key/'info.json').exists():
            check('development',key,load(work/key/'info.json')['source'])
    if (work/'crossmem/L_fixed.json').exists():
        check('engineering','crossmem',load(work/'crossmem/L_fixed.json')['source'])
    if (work/'overlap/source.json').exists():
        check('diagnostic','overlap',{'dynamic_overlap.py':load(work/'overlap/source.json')['source']})
    if (work/'stepcheck/steps.json').exists():
        steps = load(work/'stepcheck/steps.json')
        check('diagnostic','stepcheck',{'stepcheck_dynamic.py':steps['script'],
                                         'check_dynamic_release.py':steps['loader']})
    if (work/'missed/instances.json').exists():
        check('diagnostic','missed',load(work/'missed/instances.json')['files'])
    if (work/'trace/protocol.json').exists():
        check('diagnostic', 'trace', {'trace_dynamic.py':load(work/'trace/protocol.json')['script']})
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/'snapshots.csv',index)
    write_table(out/'compatibility.csv',matches)
    print('Matched', len(matches), 'source lists across',len(material),'snapshots.',count,'packet records')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--versions',type=Path)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    record(a.evidence,a.versions or a.evidence,a.root,a.out or a.root/'provenance')
