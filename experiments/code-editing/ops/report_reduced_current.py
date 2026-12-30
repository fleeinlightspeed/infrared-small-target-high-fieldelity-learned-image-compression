"""One UTF-8 comparison table for all ROI-only budgets and the historical 632-image check."""
from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path

from analyze_reduced import write
from report_reduced import combine


def records(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def report(root,out,*,primary_only=False):
    out.mkdir(parents=True,exist_ok=True)
    stages=[('主对照','roi'),('稀疏分配','sparse'),('数值复查','stable')]
    if not primary_only and json.loads((root/'matchchoice/selection.json').read_text())['run_test']:
        stages.append(('补测','match'))
    seen=set()
    result=[]
    summary={r['method']:r for r in records(root/'roi-analysis/summary.csv')}
    timings={} if primary_only else {r['method']:r for r in records(root/'roiprofile/summary.csv')}
    ordered_names=None
    for stage,tag in stages:
        stats=root/(tag+'-analysis')
        folder=root/(tag+'664')
        table=combine([folder])
        if ordered_names is None:
            ordered_names=list(table['L'])
        assert list(table['L'])==ordered_names and len(ordered_names)==664
        held=ordered_names[32:]
        assert len(held)==632
        def total(k,subset):
            return sum(table[k][n]['sse'] for n in subset)
        baseline=total('L',held)
        for r in records(stats/'summary.csv'):
            k=r['method']
            if k in seen:
                assert r['bytes']==summary[k]['bytes'] and r['total_gs']==summary[k]['total_gs']
                continue
            seen.add(k)
            ref='L' if k=='L' else r['policy']+'_roi_ref'
            gain=float(r['gain_dB'])
            before=float(summary[ref]['gain_dB'])
            proportion=100*(1-10**(-gain/10))/(1-10**(-before/10)) if k!='L' else ''
            calls=int(r['total_gs'])
            reference_calls=int(summary[ref]['total_gs'])
            saved=100*(1-calls/reference_calls) if k!='L' else ''
            stats16=timings.get(k,{})
            result.append({'方法':k,'批次':stage,'策略':r['policy'],'平均重建':r['mean_gs'],
                '最多重建':r['max_gs'],'总重建':calls,'零次图数':r['zero_calls'],
                '参照':ref,'比参照少调用百分比':saved,'目标PSNR_dB':r['target_dB'],
                '相对L增益_dB':gain,'区间下界_dB':r['gain_dB_lo95'],'区间上界_dB':r['gain_dB_hi95'],
                '相对参照保留的目标误差降幅百分比':proportion,'逐目标等权增益_dB':r['instance_dB'],
                '面积不超过16等权增益_dB':r['small_dB'],'背景变化_dB':r['background_dB'],
                '后632张目标增益_dB':10*math.log10(baseline/total(k,held)),
                '真值改善图数':r['gt_better'],'真值退化图数':r['gt_worse'],
                '沿用L图数':r['unchanged'],'检测区域退化图数':r['roi_worse'],
                '因字节回退图数':r['reverted_bytes'],'超长文件数':0,'总字节':r['bytes'],
                'bpp':r['bpp'],'平均编码_ms':r['mean_ms'],'中位编码_ms':r['median_ms'],
                'P95编码_ms':r['p95_ms'],'开发16张单图接口_ms':stats16.get('wall_ms','')})
            assert int(r['gt_better'])+int(r['gt_worse'])+int(r['unchanged'])<=664
            assert all(t['size']<=table['L'][n]['size'] for n,t in table[k].items())
            assert int(r['total_gs'])==sum(t['reconstructions'] for t in table[k].values())
    result.sort(key=lambda row:(int(row['最多重建']),float(row['平均重建']),float(row['相对L增益_dB'])))
    write(out/('current-primary.csv' if primary_only else 'current.csv'),result)
    print(len(result),'unique outputs including L')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--primary-only',action='store_true',help='Main, sparse and stability runs only. No extra timings.')
    a=p.parse_args()
    report(a.root,a.out,primary_only=a.primary_only)
