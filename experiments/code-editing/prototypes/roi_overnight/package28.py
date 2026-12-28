"""Build the portable policy-and-report archive after all selections are locked."""
import argparse
from pathlib import Path
import shutil
import tempfile
import zipfile
import torch

from shared28 import HERE,read,load,digest,save,write,fix_precision
from protocol28 import policy_path
from example28 import trace


def package(root,folder,dest):
    fix_precision()
    winner=read(root/'rl_seed.json')['seed']
    updated=read(root/'grpo/selection.json')['best']
    d=root/winner['group']
    trial=root/'grpo'/updated['trial']
    sources={'P':root/'reference/P.pt','Imit':policy_path(d,winner['epoch']),
             'Grpo':trial/('block_%04d.pt'%updated['block'])}
    reports={'P':root/'val_P.json','Imit':d/'epochs'/('epoch_%03d.json'%winner['epoch']),
             'Grpo':trial/('validation_%04d.json'%updated['block'])}
    assert digest(sources['Imit'])==winner['sha'] and digest(sources['Grpo'])==updated['sha']
    assert (root/'grpo/test.done.json').is_file()
    manifest=dict(imit=winner,grpo=updated,models={},sample='000056.png')
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        result=Path(temp)/'FTIC-ROI'
        weights=result/'weights'
        weights.mkdir(parents=True)
        for sub,names in {'roi_markov':['markov.py','aligned.py','halt.py'],
                          'roi_joint':['joint.py'],'roi_policy_v1':['policy.py'],
                          'roi_overnight':['inference28.py','example28.py']}.items():
            current=result/'prototypes'/sub
            current.mkdir(parents=True)
            for f in names:
                shutil.copy2(HERE.parent/sub/f,current/f)
        for f in folder.iterdir():
            if f.suffix in ('.html','.md','.csv','.json'):
                shutil.copy2(f,result/f.name)
        if not (result/'report.html').is_file():
            raise FileNotFoundError('Build verified report first')
        cache=root/'encoded/val/000056.pt'
        x=load(cache)
        sample=result/'example_000056.pt'
        save(sample,{k:x[k] for k in ('roi','y','mu','sigma')})
        for tag,path in sources.items():
            output=weights/(tag+'.pt')
            shutil.copy2(path,output)
            assert digest(output)==digest(path)
            record=trace(output,sample)
            ref=next(r for r in read(reports[tag])['rows'] if r['name']==manifest['sample'])
            edits=[[r['channel']*256+r['row']*16+r['col'],r['change']] for r in record
                   if r['action']=='edit']
            manifest['models'][tag]=dict(file='weights/'+output.name,sha=digest(output),
                sample_matches_gpu=edits==ref['action_list'],real_packet=ref['reason'],
                sample_bytes=ref['size'],baseline=ref['base_bytes'],example_steps=record)
        write(result/'models.json',manifest)
        (result/'使用说明.md').write_text('''# 复用策略

双击 report.html 可查看结果。README.md 说明方法、局限和测试口径。

## 逐步查看一个样本

在本目录下，用安装了 PyTorch 的 Python 环境执行以下命令。参考版本是 2.5.1，CPU 可以运行。

```bash
python prototypes/roi_overnight/example28.py weights/Imit.pt example_000056.pt --cap 32
python prototypes/roi_overnight/example28.py weights/Grpo.pt example_000056.pt --cap 32
```

P 是上一版学生，Imit 是本次按验证集冻结的模仿学习起点，Grpo 是强化学习后按验证集选出的版本。测试数据没有用来挑这三份权重。每份文件包含同样的固定响应卷积核，加载时无需另外运行教师。

样本只包含旧验证图 000056.png 的编码器特征和检测掩码。命令会逐次打印改动的位置、修改前后的整数和两个停止分数，索引从 0 开始。任一停止分数达到 0 就停止。命令不会发送动作，也不会执行熵编码。models.json 列出了服务器上该样本的实际文件选择结果。

## 在完整 FTIC-L 环境中编码

```python
import sys
sys.path.insert(0, "prototypes/roi_overnight")
from inference28 import encode, load_policy

policy = load_policy("weights/Grpo.pt", device="cuda")
out = encode(model_L, coder_L, policy, image, detector_mask, detector_box, max_edits=32)
payload = out.packet
```

model_L 和 coder_L 分别使用项目原有的 Model("L") 和 Coder(model_L)。输入是一张 256 × 256 图像、检测器的二值掩码及扩张框。完整压缩还需原始 FTIC-L 依赖。接收端只取 payload，照常解码。编码器比较试编码和原文件长度，试编码超长时自动发送原文件。
''',encoding='utf-8')
        files=sorted(f for f in result.rglob('*') if f.is_file())
        (result/'SHA256SUMS').write_text(''.join(digest(f)+'  '+str(f.relative_to(result))+'\n' for f in files))
        with zipfile.ZipFile(dest.with_suffix('.part'),'w',compression=zipfile.ZIP_DEFLATED) as archive:
            for f in files+[result/'SHA256SUMS']:
                archive.write(f,f.relative_to(result.parent))
        dest.with_suffix('.part').replace(dest)
    with zipfile.ZipFile(dest) as test:
        assert test.testzip() is None
    print(dest,dest.stat().st_size,digest(dest))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('evidence',type=Path)
    p.add_argument('reports',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    package(a.evidence,a.reports,a.output)
