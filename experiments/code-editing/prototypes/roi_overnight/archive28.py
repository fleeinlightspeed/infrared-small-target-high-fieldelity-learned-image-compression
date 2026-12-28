"""Produce a self-contained evidence archive. No SSH profile or credentials."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile


def sha(path):
    with path.open('rb') as stream:
        h=hashlib.sha256()
        while (chunk:=stream.read(1<<20)):
            h.update(chunk)
    return h.hexdigest()


def scan(source,suffixes=None):
    for f in sorted(source.rglob('*')):
        if not f.is_file() or f.is_symlink():
            continue
        if any(s.startswith('.') or s=='__pycache__' for s in f.relative_to(source).parts):
            continue
        if suffixes is not None and f.suffix not in suffixes:
            continue
        assert f.suffix not in ('.pem','.key','.env','.ssh','.part','.partial')
        yield f


def inspect_archive(path):
    counts={}
    expected=None
    prefix='FTIC-ROI-research/'
    with tarfile.open(path,mode='r|xz') as archive:
        for f in archive:
            assert f.isfile() and f.name.startswith(prefix)
            name=f.name[len(prefix):]
            assert name not in counts and '..' not in Path(name).parts and not Path(name).is_absolute()
            handle=archive.extractfile(f)
            if name=='SHA256SUMS':
                expected={item[66:]:item[:64] for item in handle.read().decode().splitlines()}
                continue
            data=hashlib.sha256()
            while (chunk:=handle.read(1<<18)):
                data.update(chunk)
            counts[name]=data.hexdigest()
    assert expected==counts and counts
    print('VERIFIED',path,len(counts),path.stat().st_size,sha(path),flush=True)
    return counts


def create(root,out,dest,stage):
    assert __debug__
    here=Path(__file__).resolve().parent
    project=here.parents[1]
    assert project.name=='code-editing'
    items={}
    def add(key,f):
        assert key not in items and f.is_file()
        items[key]=f
    if stage in ('dagger','full'):
        dirs=[root/'reference',root/'encoded',root/'code',root/'large']
        dirs+=[d for d in sorted(root.iterdir()) if d.is_dir() and len(d.name)==3
               and d.name[0] in 'CNMW' and d.name[1:].isdigit()]
        for d in dirs:
            assert d.exists()
            if len(d.name)==3:
                assert (d/'test.done.json').exists() and (d/'audit_test.csv').exists()
            for f in scan(d):
                add('evidence/'+str(f.relative_to(root)),f)
        for f in root.iterdir():
            if f.is_file() and (f.name.endswith('_likelihood.json') or
                f.name in ('val_P.json','pilot.json','prefix_check.json','base16.json','confidence_old16.csv')):
                add('evidence/'+f.name,f)
    if stage in ('grpo','full'):
        for d in [root/'grpo',root/'logs']:
            if d.exists():
                for f in scan(d):
                    add('evidence/'+str(f.relative_to(root)),f)
        for f in sorted(root.iterdir()):
            if f.is_file() and (f.suffix in ('.log','.exit') or f.name.startswith('late') or f.name=='rl_seed.json'):
                add('evidence/'+f.name,f)
        for f in scan(out,{'.md','.html','.csv','.json'}):
            add('results/'+str(f.relative_to(out)),f)
        for d in [project/'src',project/'prototypes']:
            for f in scan(d,{'.md','.py','.html'}):
                add('experiments/code-editing/'+str(f.relative_to(project)),f)
        add('experiments/code-editing/refs/frozen.json',root/'code/refs/frozen.json')
        add('large/split.json',root/'large/split.json')
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        temp=Path(folder)
        readme=temp/'readme'
        readme.write_text('''# FTIC-L 潜变量修正复核包

分卷版请将 dagger 和 grpo 两份压缩包解到同一目录，合并 FTIC-ROI-research 下的不同文件。单卷完整包可直接解压。先看 results/README.md、results/report.html 和 experiments/code-editing/prototypes/roi_overnight/METHOD.md。

进入 FTIC-ROI-research 后，在装有 PyTorch 2.5.1 与 NumPy 的 Python 环境中运行

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python experiments/code-editing/prototypes/roi_overnight/recheck28.py evidence reproduced
```

该命令核对冻结权重、历轮采集、训练配比及索引、停止头、GRPO 轨迹和奖励、分组规则、测试文件哈希、长度和记录的质量指标，并重建汇总表和交互报告。先校验档案，再运行复核。源数据、整个压缩网络和熵编码依赖另存，离线复核不会再次神经解码。服务器上的训练复跑方式见 RUN.md。请仅加载可信的模型文件。

每个动作 epoch 的完整策略可从 evidence/组号/policy/epoch_XXX.pt 读取。停止头历史和优化器分别在 heads 和 action 下。执行时只需选定的策略。强化学习权重保存在 evidence/grpo/试验号/block_XXXX.pt。
''',encoding='utf-8')
        if stage!='dagger':
            add('复核说明.md',readme)
        sums=temp/'manifest'
        sums.write_text(''.join(sha(f)+'  '+key+'\n' for key,f in items.items()))
        add('SHA256SUMS' if stage=='full' else 'SHA256SUMS.'+stage,sums)
        tmp=dest.with_suffix('.part')
        with tmp.open('wb') as stream:
            proc=subprocess.Popen(['xz','-3','-T2','--block-size=128MiB','--stdout'],stdin=subprocess.PIPE,stdout=stream)
            with tarfile.open(fileobj=proc.stdin,mode='w|',bufsize=1<<20) as archive:
                for key,f in items.items():
                    archive.add(f,arcname='FTIC-ROI-research/'+key,recursive=False)
            proc.stdin.close()
            assert proc.wait()==0
        tmp.replace(dest)
    print('CREATED',dest,len(items),dest.stat().st_size,flush=True)
    if stage=='full':
        inspect_archive(dest)
    else:
        subprocess.run(['xz','--test',str(dest)],check=True)
        print('INTEGRITY',sha(dest))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('evidence',type=Path)
    parser.add_argument('tables',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--stage',default='full',choices=['dagger','grpo','full'])
    args=parser.parse_args()
    create(args.evidence,args.tables,args.dest,args.stage)
