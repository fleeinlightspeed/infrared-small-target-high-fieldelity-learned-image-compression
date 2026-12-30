"""Build a local navigation page for the verified experimental record."""
from pathlib import Path
from datetime import datetime,timezone
import csv,json
ROOT=Path(__file__).resolve().parents[1]
def read(path): return json.loads(path.read_text())
def title(arm):
    f=ROOT/'notes'/(arm+'-plan.md')
    if not f.exists(): return arm
    return f.read_text().splitlines()[0].split('·')[-1].strip().replace('|','/')
def write():
    histories=[]
    for p in (ROOT/'runs').glob('*/*/verified.json'):
        data=read(p)
        m=data['metrics']
        k=m['arm'];ref=m['parent']
        cmp=data['contrasts'][ref]
        delta='{delta:+.3f} [{lo:+.3f}, {hi:+.3f}]'.format(**cmp)
        line=('| [{k}](notes/{k}.md) | [{label}](notes/{k}-plan.md) | {n} | {gain:+.3f} | {ref} | {delta} | {win}/{tie}/{loss} | {worse} | {ms:.0f} | {synth:.2f} | [明细](runs/{k}/{split}/verified.json) |'.format(
            k=k,label=title(k),ref=ref,delta=delta,win=cmp['win'],tie=cmp['tie'],loss=cmp['loss'],**m))
        histories.append((m['start'],m['end'],k,line))
    histories.sort()
    for x,y in zip(histories,histories[1:]):
        assert x[1]<=y[0],(x[2],y[2])
    lines=['# 逐项实验记录','',
           '按服务器实际执行顺序排列。点击编号看本次判断，点击名称看开展前登记的问题和条件。训练日志和导出的权重存放在各项 runs 目录。','',
           '目标增益以同图 L 为基准，单位为 dB。配对差值为本项减去所列对照。胜、平、负比较同图 GT 平方误差，恶化张数以 L 为基准。耗时是含 L 的编码均值。重建列是编码端平均图像合成次数。表内所有文件均按图限长并实际解码。','',
           '[协议](PROTOCOL.md)　[范围](COVERAGE.md)　[指标](metrics.csv)　[配对结果](pairs.csv)','',
           '| 编号 | 实验 | 图数 | 目标增益 | 对照 | 配对差及 95% 区间 | 胜/平/负 | 比 L 差 | ms | 重建 | 核验 |',
           '|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|']
    lines.extend(t[-1] for t in histories)
    runs=[]
    for p in sorted((ROOT/'runs').glob('*/start')):
        folder=p.parent
        if not (folder/'end').is_file():continue
        start=p.read_text().strip()
        end=(folder/'end').read_text().strip()
        status=(folder/'status').read_text().strip()
        runs.append((start,end,folder.name,status))
    runs.sort()
    for a,b in zip(runs,runs[1:]):
        assert a[1]<=b[0],(a[2],b[2])
    others=[r for r in runs if r[2] not in {v[2] for v in histories}]
    if others:
        lines.extend(['','## 单独核查与异常','',
              '这些任务不计入上面的全量文件对比。成功任务记录数据、权重或独立打包核验。未成功项保留日志与原因。','',
              '| 编号 | 任务 | 状态 | UTC 起止 | 日志 |','|---|---|---|---|---|'])
        for start,end,k,status in others:
            item='['+k+'](notes/'+k+'.md)' if (ROOT/'notes'/(k+'.md')).exists() else k
            name='['+title(k)+'](notes/'+k+'-plan.md)' if (ROOT/'notes'/(k+'-plan.md')).exists() else title(k)
            lines.append('| '+item+' | '+name+' | '+('完成' if status=='0' else '中断 '+status)+' | '+start+' 至 '+end+' | [日志](runs/'+k+'/run.log) |')
    partial=[p.parent for p in (ROOT/'runs').glob('*/start') if not (p.parent/'end').exists()]
    if partial:
        lines.extend(['','## 未写出结束记录的任务','','仅保留启动记录和已知进度，不估计完成时间，不计入上面的结果。',''])
        for folder in sorted(partial):
            k=folder.name
            t=(folder/'start').read_text().strip()
            lines.extend([f'* [{k}](notes/{k}.md) 于 {t} 启动。[原计划](notes/{k}-plan.md) · [最后的日志](runs/{k}/run.log)'])
    lines.extend(['','## 逐项判断',''])
    for start,end,k,line in runs:
        p=ROOT/'notes'/(k+'.md')
        if p.exists():
            text=p.read_text().strip().splitlines()[1:]
            lines.append('### '+k+'　'+title(k))
            lines.append('')
            lines+=text
            lines.append('')
    (ROOT/'LEDGER.md').write_text('\n'.join(lines)+'\n')
    print(len(histories),'verified file comparisons with non-overlapping runs')
if __name__=='__main__': write()

