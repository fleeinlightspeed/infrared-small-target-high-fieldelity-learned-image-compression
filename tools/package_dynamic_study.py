"""Build two private supplements using explicit file allowlists and packet hashes.

No input archives, service credentials, base models, prediction caches or Git
working directories are copied. The frame archive and example windows contain
derivatives of controlled data. Treat both archives as research-only material.
"""
import argparse
import os
from pathlib import Path
import re
import tarfile
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

import audit_dynamic_training as train
from dynamic_provenance import RUNS
from replay_dynamic import ALIAS, LIVE, PRIMARY, TABLE
from verify_overnight import ROOT, RESULTS, load, sha

CE = ROOT/'experiments/code-editing'
CHAPTER = Path('dynamic-1227')
EXTENSIONS = {'.py','.csv','.json','.jsonl','.log','.html','.md','.txt','.pt','.tgz','.svg','.flx'}


class Archive:
    def __init__(self, target, name):
        self.target, self.top, self.entries = target, name, {}

    def add(self, key, source, expected=None):
        key = Path(key)
        assert key.suffix in EXTENSIONS and not key.is_absolute() and '..' not in key.parts
        assert all(re.fullmatch(r'[A-Za-z0-9_.-]+',p) for p in key.parts),key
        if isinstance(source, Path):
            assert source.is_file(),source
        entry = (source, expected)
        if key in self.entries:
            existing, digest = self.entries[key]
            assert source == existing and (not expected or not digest or digest == expected),key
            entry = (source,expected or digest)
        self.entries[key] = entry

    def save(self):
        index = {}
        assert not self.target.exists()
        tmp = self.target.with_suffix(self.target.suffix+'.part')
        def put(bundle,k,data):
            if k.suffix in ('.md','.py','.html','.json','.log','.jsonl','.txt'):
                assert not re.search(rb'-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|tskey-(?:auth|api|client|oauth)-[A-Za-z0-9-]{8,}',data),k
            info = ZipInfo(self.top+'/'+k.as_posix(),date_time=(2026,12,27,0,0,0))
            info.external_attr = 0o100644<<16
            info.compress_type = ZIP_DEFLATED
            bundle.writestr(info,data)
        with ZipFile(tmp,'x',allowZip64=True) as bundle:
            for k,(p,h) in sorted(self.entries.items()):
                data = p.read_bytes() if isinstance(p,Path) else p
                index[k] = sha(data)
                if h:
                    assert h == index[k],k
                put(bundle,k,data)
            data = ''.join(f'{v}  {k.as_posix()}\n' for k,v in index.items()).encode()
            index[Path('SHA256SUMS')] = sha(data)
            put(bundle,Path('SHA256SUMS'),data)
        with ZipFile(tmp) as bundle:
            assert len(bundle.infolist()) == len(index)
            for k,h in index.items():
                assert sha(bundle.read(self.top+'/'+k.as_posix()))==h,k
        os.replace(tmp,self.target)
        print(self.target,sha(self.target.read_bytes()),len(index),'files',self.target.stat().st_size,'bytes')


def selected(dev):
    for file in sorted(TABLE.glob('*/audit.json')):
        if not dev or file.parent.name not in PRIMARY:
            yield file.parent.name, load(file)


def frames(a):
    store=Archive(a.out,'ftic-dynamic-frames')
    files = 0
    for case,entry in selected(a.development):
        count = 0
        folder = ALIAS.get(case,case)
        for split,info in entry['splits'].items():
            d = CHAPTER/folder/split
            base = a.inputs/d
            for key,h in info['files'].items():
                store.add(d/key,base/key,h)
            for n in info['names']:
                k = Path(n).stem
                item = d/'frames'/(k+'.json')
                store.add(item,a.inputs/item)
                rows = load(a.inputs/item)
                assert [r['method'] for r in rows]==['L']+[r['name'] for r in entry['config']]
                for r in rows:
                    name = k+'_'+r['method']+'.flx'
                    assert r['name']==n and (base/'frames'/name).stat().st_size == r['size']
                    store.add(d/'frames'/name,base/'frames'/name,r['sha'])
                    count += 1
        assert count==entry['frames'],case
        files += count
    print('Packets',files,flush=True)
    store.add('README.md', (f'# FTIC-L 编码记录\n\n共 {files:,} 份完整文件，含原始 L、回退与对照。'
        '非单位量化采用 CEL1，扩展名仍为 .flx。各目录含逐图解码测量及文件摘要。'
        '和 ftic-dynamic-study 平行解压，在后者运行 python tools/replay_dynamic.py。'
        '压缩文件是数据集的衍生资料，仅供有权使用相应数据的研究者内部核验。\n').encode())
    store.save()


def study(a):
    store = Archive(a.out, 'ftic-dynamic-study')
    primary = Path('evidence')
    def evidence(rel, h=None):
        store.add(primary/rel,a.inputs/rel,h)
    def copy(file):
        store.add(file.relative_to(ROOT),file)
    # Snapshots contain executable sources and configuration manifests only.
    code = set()
    for version in sorted(a.snapshots.glob('v[0-9][0-9].tgz')):
        with tarfile.open(version,'r:gz') as tar:
            for member in tar:
                f = Path(member.name)
                if member.isdir():
                    continue
                assert member.isfile() and not f.is_absolute() and '..' not in f.parts
                assert f.suffix in ('.py','.json')
                if f.suffix=='.py':
                    code.add(f)
        store.add(primary/'snapshots'/version.name,version)
    for rel in sorted(code):
        copy(CE/rel)
    # The simulated codec in test_seq_steps imports this helper at module load.
    # It is outside the frozen prediction source list and is not needed at runtime.
    for f in ['src/seq_infer.py','ops/test_trace_dynamic.py','ops/test_dynamic_cost.py',
              'ops/prepare_policy_masks.py','requirements-gpu.txt',
              'requirements-cpu.txt','docs/deploy_dynamic.md','docs/dynamic_policy.md','docs/accelerate_dynamic.md',
              'inputs/test.txt','inputs/native/test.txt','inputs/native/train.txt']:
        copy(CE/f)
    tools = ROOT/'tools'
    for pattern in ['*dynamic*.py','dynamic*.html','verify_overnight.py',
                    'compare_response_detection.py','package_response.py','response_edges.py']:
        for file in tools.glob(pattern):
            copy(file)
    for file in ['seq32/split.json','budget664/details.csv','budget664/instances.csv',
                 'budget664/detectors_by_image.csv','overnight-1227/test/details.csv',
                 'overnight-1227/frozen.json','overnight-1227/edges/metrics.csv']:
        copy(RESULTS/file)
    for f in TABLE.rglob('*'):
        if f.is_file() and f.suffix in ('.md','.csv','.svg','.json'):
            if not a.development or f.relative_to(TABLE).parts[0] not in PRIMARY:
                copy(f)
    for _, info in selected(a.development):
        for row in info['config']:
            for tag in ('weights','world_weights','templates'):
                if tag in row:
                    p = Path(row[tag])
                    assert p.parts[0] in ('dynamic-1227','overnight-1227') and p.suffix=='.pt'
                    evidence(p,row[tag+'_sha256'])
    for key in RUNS:
        evidence(CHAPTER/key/'config.json')
    for key in train.DEFAULT:
        base = CHAPTER/key
        evidence(base/'metrics.jsonl')
        for file in (a.inputs/base).glob('*_best.pt'):
            evidence(base/file.name)
    for key in ('world','spatial','spatial128'):
        for f in ('metrics.jsonl','world.pt'):
            evidence(CHAPTER/key/f)
        evidence(CHAPTER/(key+'.log'))
    for key in ('wide','terminaldata','maps','derivatives'):
        evidence(CHAPTER/key/'hashes.json')
    for item in ('head/summary.json','head/risk.pt','rate/records.json','diagnose/overlap.json',
                 'diagnose/discrepancy.json','ridge/report.json','ridge/map.pt','mixed/info.json',
                 'mixed/mixed.pt','coverage/summary.json','screen2/options.json','screen2/estimates.csv',
                 'sinspect/options.json','sinspect/estimates.csv','cli25/result.json'):
        evidence(CHAPTER/item)
    if not a.development:
        for key in ['detection','cases','missed','benchmark','memory','trace','overlap','edges','stepcheck',
                    'seam','transformsmoke','transform','crossmem','endpointdata','endpointverify',
                    *[s for s,_ in LIVE]]:
            folder = CHAPTER/key
            assert (a.inputs/folder).is_dir(),folder
            for file in (a.inputs/folder).iterdir():
                suffixes = ('.json','.flx') if key=='endpointverify' else ('.json','.csv')
                assert file.is_file() and file.suffix in suffixes,file
                evidence(folder/file.name)
    store.add('README.md', ('# FTIC-L 单次策略前向实验\n\n'
        '先读 [实验结果](results/dynamic-1227/README.md) 与 [复现实验](results/dynamic-1227/reproduction.md)。'
        '建议使用 Python 3.11 或 3.12、NumPy 及 SciPy。仅复核训练记录可运行 '
        '`python tools/replay_dynamic.py --training-only`。将帧包解压到此目录的同级，再执行 '
        '`python tools/replay_dynamic.py`。这会独立核对文件、复算统计和置信区间，不需要 GPU。'
        '实际解码、训练和完整复现另需原有资产。实验包含受控数据的局部窗口，仅限内部复核。\n').encode())
    store.save()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('study','frames'))
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--snapshots',type=Path)
    p.add_argument('--development',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.snapshots = a.snapshots or (a.inputs/'snapshots' if (a.inputs/'snapshots').exists() else a.inputs)
    if not a.development:
        assert all((TABLE/k/'audit.json').is_file() for k in PRIMARY)
    (study if a.kind=='study' else frames)(a)
