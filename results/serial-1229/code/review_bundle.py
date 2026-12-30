"""Create an offline review copy. No credentials, original images or training cache."""
import hashlib,sys,os,re,zipfile,json
from pathlib import Path
from report import ROOT,read
from check_legacy import hashfile
repo=ROOT.parents[1]
dest=ROOT/'FTIC-serial-1229-results.zip'
def check(q):
    if q.is_symlink() or not q.is_file() or '__pycache__' in q.parts:return False
    r=q.relative_to(ROOT)
    if q==dest or q==dest.with_suffix('.zip.sha256'):return False
    if r.parts[:3]==('assets','saturday','original') and q.name=='epoch_100.pt':return True
    if q.suffix=='.pt' and (r.parts[:2]==('assets','upstream') or
                            (len(r.parts)>2 and r.parts[0]=='runs' and r.parts[1].startswith(('J0','SA09')))):
        return True
    if r.parts[0]=='encoder':return False
    if len(r.parts)>2 and r.parts[0]=='runs' and r.parts[1] in ('X04','X05','X06','X07','X08','X09','G01','G05','G06'):
        if r.name in ('final.pt','delta.pt'):return True
    if q.name=='final.pt' and r.parts[0]=='runs' and r.parts[1] in ('M07','M08','M09'):return True
    if q.name in ('command','end','start','status'):return True
    if q.suffix=='.zip':return q.name=='FTIC-L-zero-encoder.zip'
    if q.suffix in ('.flx','.pkt','.log','.jsonl','.csv','.json','.md','.cjs','.png','.html','.sha256','.py','.sh'):return True
    return False
def assemble():
    register=read(ROOT/'serial_check.json')
    items={q for q in ROOT.rglob('*') if check(q)}
    extern={ROOT.parent/'r4-block-grpo/A1/hold-00.json',ROOT.parent/'reduced-followup/stable664/rows.json'}
    extern.update(ROOT.parent/name for name in ('phase664/details.csv','budget664/details.csv','block664/details.csv','phase664/instances.csv','phase664/side.csv',
                             'codec/joint32/by_image.csv','codec/factor32/by_image.csv'))
    for f in [*ROOT.glob('*.md'),*ROOT.glob('notes/*.md')]:
        for v in re.findall(r'\]\(([^ )]+)\)',f.read_text()):
            if v.startswith(('http','#')):continue
            q=(f.parent/v).resolve()
            assert q.exists() and q.is_relative_to(repo),q
            if q.is_file() and (not q.is_relative_to(ROOT) or q.suffix in ('.pt','.txt') or q.is_relative_to(ROOT/'encoder')):extern.add(q)
            if q.is_dir() and q.name=='roi664':extern.update(q.glob('*.json'))
    items|=extern
    assert all(q.is_file() and not q.is_symlink() and q.is_relative_to(repo) for q in items)
    bad=re.compile(rb'(?:-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|(?:api[_-]?key|password|auth[_-]?token)\s*[:=]\s*[\'\"][^\'\"]{6,})',re.I)
    doc="""# FTIC-L 逐项复核

请先打开 [报告](results/serial-1229/README.md) 或 [独立交互表](results/serial-1229/VIEW.html)。后者可直接在本地浏览器离线查看，无需联网。主表中的图是重复使用的评测图，试验次数不等于独立图像数量。

压缩包包含本次结果、每项计划与判断、可在本地检查的真实交付 FLX1 和 L、逐图读数、训练日志和单独的零重建编码器 ZIP。另含[八项训练简化对照](results/serial-1229/NECESSITY.md)、周六搜索结果、A 分支的原归档及实测数据、配套网络的原权重和复训权重。具体复现范围见[周六分支](results/serial-1229/SATURDAY.md)。模型训练、外部主干、检测器、全部历史目录和候选缓存仍在对应的原始工程中。部分旧链接需要在原工程查看。部署包的适用范围见 [交付核验](results/serial-1229/DELIVERY.md)。不能只靠这个包从头训练。

若已安装 Python 3.11 和 NumPy，在解压后的根目录可独立复核全部新文件和实验顺序。

```bash
sha256sum --check --quiet SHA256SUMS
python3 results/serial-1229/code/record_check.py
python3 results/serial-1229/code/check_metrics.py
python3 results/serial-1229/code/packet_audit.py
python3 results/serial-1229/code/upstream_review.py
python3 results/serial-1229/code/direct_boundary.py
python3 results/serial-1229/code/necessity.py
python3 results/serial-1229/code/proxy_budget.py
python3 results/serial-1229/code/direct_interaction.py
python3 results/serial-1229/code/saturday_search.py
python3 results/serial-1229/code/older_pairs.py all
python3 results/serial-1229/code/saturday_archive.py
python3 results/serial-1229/code/side_fit_check.py
python3 results/serial-1229/code/side_check.py SA26
python3 results/serial-1229/code/a_cap_audit.py
python3 results/serial-1229/code/a_packet_check.py
```
"""
    root='FTIC-serial-1229/'
    manifest={}
    def add(blob,name,store=False):
        assert name not in manifest and '..' not in Path(name).parts and not name.startswith('/')
        manifest[name]=hashlib.sha256(blob).hexdigest()
        z.writestr(root+name,blob,compress_type=zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED)
    pending=dest.with_suffix('.zip.building')
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        add(doc.encode(),'README.md')
        for q in sorted(items):
            blob=q.read_bytes()
            if q.suffix not in ('.flx','.pkt','.png','.zip','.pt'):
                assert not bad.search(blob),q
            add(blob,str(q.relative_to(repo)),q.suffix in ('.flx','.pkt','.png','.zip'))
        checksum=''.join(h+'  '+sub+'\n' for sub,h in manifest.items())
        z.writestr(root+'SHA256SUMS',checksum)
    with zipfile.ZipFile(pending) as z:
        assert len(z.infolist())==len(manifest)+1
        assert z.read(root+'SHA256SUMS').decode()==checksum
        for sub,h in manifest.items():
            assert hashlib.sha256(z.read(root+sub)).hexdigest()==h
    h=hashfile(pending)
    pending.replace(dest)
    dest.with_suffix('.zip.sha256').write_text(h+'  '+dest.name+'\n')
    print(dest.name,len(manifest)+1,dest.stat().st_size,h,'full file comparisons',sum(register['conditions'].values()))
if __name__=='__main__':assemble()
