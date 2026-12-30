"""Match archived evaluation and training hashes and check private split separation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(code,results):
    first = results/'reduced-1228'
    second = results/'reduced-followup'
    paths = [*code.glob('src/*.py'), *code.glob('ops/*.py'), *first.glob('snapshots/*'),
             *second.glob('initial-sources/*'), *code.glob('prototypes/reduced_gain/*.py')]
    table = {digest(p):p for p in paths if p.is_file()}
    cfg = code/'compact.json'
    if not cfg.exists():
        cfg = code/'../../results/dynamic-1227/compact.json'
    compact = json.loads(cfg.read_text())
    fit = json.loads((first/'proxy/fit.json').read_text())
    split = {k:set(fit[k]) for k in ('train','dev')}
    for k,f in [('val','val3'),('test','test664')]:
        split[k]=set(json.loads((first/f/'config.json').read_text())['names'])
    assert {k:len(v) for k,v in split.items()}==dict(train=583,dev=64,val=16,test=664)
    for k,names in split.items():
        assert all(names.isdisjoint(other) for label,other in split.items() if label!=k)
    configs = {}
    weights = set()
    verified = 0
    for root in (first,second):
        weights.update(digest(p) for p in root.glob('*/*.pt'))
    weights.update(digest(p) for p in (code/'weights').glob('*.pt'))
    for root in (first,second):
        for path in sorted(root.glob('*/config.json')):
            data = json.loads(path.read_text())
            label = str(path.relative_to(results))
            phase = data['split']
            assert phase in ('test','hold','val')
            assert data['config']==compact,(label,'policy mismatch')
            assert set(data['names'])==split['dev' if phase=='hold' else phase]
            assert len(data['names'])==len(set(data['names']))
            for name,h in data['sources'].items():
                if h not in table:
                    raise AssertionError((label,name,h))
                verified+=1
            if phase=='test':
                manifest = {'test664':'test_reduced.json','follow664':'follow664_reduced.json',
                            'gain664':'gain664_reduced.json','area664':'area_reduced.json',
                            'block664':'block664_reduced.json',
                            'split664':'split664_reduced.json',
                            'margin664':'margin664_reduced.json',
                            'stable664':'stable664_reduced.json',
                            'sparse664':'sparse664_reduced.json',
                            'match664':'match664_reduced.json',
                            'roi664':'roi664_reduced.json'}[path.parent.name]
                assert data['jobs']==json.loads((code/'ops'/manifest).read_text())
                for job in data['jobs']:
                    for key in ('sha256','refiner_sha256'):
                        if key in job:
                            assert job[key] in weights, (label,job['name'],key)
            configs[label] = dict(phase=phase,images=len(data['names']),source_count=len(data['sources']))
        for path in sorted(root.glob('*/fit.json')):
            data = json.loads(path.read_text())
            label = str(path.relative_to(results))
            assert data['code'] in table,(label,data['code'])
            if 'model_source' in data:
                assert data['model_source'] in table
            if 'augmentation_source' in data:
                assert data['augmentation_source'] in table
            assert set(data['train'])==split['train'] and set(data['dev'])==split['dev']
            if 'config' in data:
                assert data['config']==digest(cfg)
            verified+=1
            configs[label] = dict(phase='fit',images=len(data['train']),source_count=1)
    scores = json.loads((second/'gates/scores.json').read_text())
    assert set(scores)==split['dev']|split['val']
    return dict(split={k:len(v) for k,v in split.items()},disjoint=True,
                matched_source_references=verified,manifest_sha256=digest(cfg),files=configs)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--code',type=Path,default=Path(__file__).resolve().parents[1])
    args = p.parse_args()
    print(json.dumps(verify(args.code,args.results),indent=2))
