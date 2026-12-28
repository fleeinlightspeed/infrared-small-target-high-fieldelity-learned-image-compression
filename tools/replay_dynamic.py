"""Recompute the study from archived training logs and complete packet records.

Use the two unpacked archives side by side. CPU only. No torch and no images
required. This verifies the stored decoder measurements, not the act of decoding.
"""
import argparse
import contextlib
import csv
import io
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

import audit_dynamic_training as training
import compare_response_detection as detection
import dynamic_adoption as adoption
import dynamic_accelerated as accelerated
import dynamic_calibration as calibration
import dynamic_bytes as accounting
import dynamic_boundaries as boundaries
import dynamic_cases as cases
import dynamic_history as history
import dynamic_endpoint_study as endpoints
import dynamic_headroom as headroom
import dynamic_controls as controls
import dynamic_mechanism as mechanism
import dynamic_paths as paths
import dynamic_provenance as provenance
import dynamic_rates as rates
import dynamic_repeats as repeats
import dynamic_results as results
import dynamic_subgroups as subgroups
import dynamic_seam as seam
import dynamic_transform as transforms
import dynamic_support as support
import dynamic_steps as steps
import dynamic_timing as timing
from verify_overnight import ROOT, RESULTS, load, sha


TABLE = RESULTS/'dynamic-1227'
EXTERNAL = ('IRSTD-1K','SIRST')
RATES = tuple(key for dy,key in rates.POINTS if dy != 1.)
PRIMARY = ('test', *RATES, *EXTERNAL)
ALIAS = dict(smokep075='p075', smokep125='p125', **{k:'external' for k in EXTERNAL})
LIVE = [('live25','test'), ('liveq','q125'), ('liveext','IRSTD-1K'), ('livesirst','SIRST')]


def check_index(home):
    index = home/'SHA256SUMS'
    if not index.is_file():
        raise FileNotFoundError(f'Missing archive index {index}. Use --no-index for an unbundled working tree.')
    found = set()
    for line in index.read_text().splitlines():
        want, name = line.split('  ',1)
        file = (home/name).resolve()
        assert file.is_relative_to(home.resolve()) and file not in found
        assert file.is_file() and sha(file.read_bytes()) == want, name
        found.add(file)
    assert len(found) >= 100
    print('Verified',len(found),'files in',home.name,flush=True)


def records(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def same(expected, fresh):
    assert expected.is_file() and fresh.is_file(),(expected,fresh)
    if expected.read_bytes() == fresh.read_bytes():
        return
    if expected.suffix == '.json':
        assert load(expected) == load(fresh),expected
        return
    assert expected.suffix == '.csv', expected
    for number, (a,b) in enumerate(zip(records(expected),records(fresh),strict=True),start=2):
        assert a.keys()==b.keys(),expected
        for k,x in a.items():
            y = b[k]
            if x!=y:
                assert any(t in x or t in y for t in ('.','e-','e+')),(expected,number,k,x,y)
                assert math.isclose(float(x),float(y),rel_tol=5.e-11,abs_tol=5.e-10),(expected,number,k,x,y)


def report_frame(name, a, folder):
    original = TABLE/name
    catalog = load(original/'audit.json')
    data = a.frames/'dynamic-1227'/ALIAS.get(name,name)
    assert data.resolve().is_relative_to(a.frames.resolve())
    dirs = [data/s for s in catalog['splits']]
    refs = list(dict.fromkeys(row['reference'] for row in records(original/'contrasts.csv')))
    assert refs[0] == 'L'
    lock = TABLE/('frozen.json' if name=='test' else 'compact.json') if name in PRIMARY else None
    opt = SimpleNamespace(dirs=dirs,weights=a.evidence,lock=lock,anchor=name=='test',
                          reference=refs,out=folder/name,resamples=catalog['resamples'])
    with contextlib.redirect_stdout(io.StringIO()):
        results.report(opt)
    for path in opt.out.iterdir():
        same(original/path.name, path)
    print(name,catalog['images'],'images',catalog['frames'],'packets',flush=True)
    return catalog['frames']


def train(a, folder):
    training.audit(a.evidence, folder/'training', training.DEFAULT)
    training.rates(a.evidence, folder/'training')
    calibration.audit(a.evidence, folder/'calibration')
    versions = a.versions or (a.evidence/'snapshots' if (a.evidence/'snapshots').exists() else a.evidence)
    provenance.record(a.evidence, versions, TABLE, folder/'provenance')
    cases.cli(a.evidence/'dynamic-1227/cli25/result.json', TABLE/'preformal')


def additional(a, folder):
    work = a.evidence/'dynamic-1227'
    controls.run(folder/'test', RESULTS/'overnight-1227/test', TABLE/'frozen.json', TABLE/'sources.json')
    adoption.analyze(folder/'test',folder/'test')
    history.audit(folder/'test',RESULTS/'overnight-1227/test',folder/'test')
    for key in ('test', *EXTERNAL):
        subgroups.summarize(folder/key)
    support.run(work/'overlap',folder,folder/'support')
    rates.run(folder, folder/'rates')
    accounting.run(a.frames/'dynamic-1227',folder,folder/'rates')
    with contextlib.redirect_stdout(io.StringIO()):
        detection.compare(SimpleNamespace(audit=work/'detection',out=folder/'test',table=folder/'test'))
    cases.check(work/'cases/cases.json',folder/'test',folder/'test')
    cases.missed(work/'missed/instances.json',folder/'test',folder/'test')
    boundaries.audit(work/'edges',folder/'test',folder/'edges')
    seam.audit(work/'seam',folder/'test',folder/'seam')
    mechanism.audit(work/'trace',folder/'test',folder/'mechanism')
    headroom.audit(folder/'test',folder/'mechanism')
    steps.audit(work/'stepcheck',TABLE,folder/'timing')
    transforms.audit(work,TABLE,folder/'timing')
    accelerated.audit(work/'crossmem',folder,folder/'timing')
    endpoints.audit(work/'endpointdata',TABLE,folder/'endpoint',work/'endpointverify')
    timing.run(SimpleNamespace(root=folder, out=folder/'timing', benchmark=work/'benchmark',
              memory=work/'memory',live=[(work/tag, k) for tag,k in LIVE]))


def replay(a, folder):
    if not a.no_index:
        check_index(ROOT)
        if not a.training_only:
            check_index(a.frames)
    assert a.evidence.is_dir()
    if not a.training_only:
        assert (a.frames/'dynamic-1227').is_dir(),a.frames
    for f in ('frozen','compact','sources','rotation'):
        (folder/(f+'.json')).write_bytes((TABLE/(f+'.json')).read_bytes())
    total = 0
    if not a.formal_only:
        train(a,folder)
        if not a.training_only:
            for p in sorted(TABLE.glob('*/audit.json')):
                if p.parent.name not in PRIMARY:
                    total += report_frame(p.parent.name,a,folder)
            paths.report(a.frames/'dynamic-1227',folder/'paths',a.evidence/'dynamic-1227/diagnose')
            repeats.summarize(folder,folder/'repeats')
    if not a.development_only and not a.training_only:
        for key in PRIMARY:
            total += report_frame(key,a,folder)
        additional(a,folder)
    count = 0
    for f in folder.glob('*/*'):
        key = f.relative_to(folder)
        if f.parent.name == 'provenance' and not (TABLE/key).exists() and a.development_only:
            continue
        same(TABLE/key,f)
        count += 1
    print('Reproduced',count,'tables or logs from',total,'archived frames',flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Verification requires assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence', type=Path, default=ROOT/'evidence')
    p.add_argument('--frames', type=Path, default=ROOT.parent/'ftic-dynamic-frames')
    p.add_argument('--versions', type=Path)
    p.add_argument('--no-index', action='store_true',
                   help='Unpacked working tree only. Skip SHA256SUMS, still verify individual packet hashes.')
    scope = p.add_mutually_exclusive_group()
    scope.add_argument('--training-only', action='store_true')
    scope.add_argument('--development-only', action='store_true')
    scope.add_argument('--formal-only', action='store_true')
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        replay(args,Path(tmp))
