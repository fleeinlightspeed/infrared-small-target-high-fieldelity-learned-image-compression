"""Visualize heterogeneity and the remaining selected reverse edits. No inference."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties


def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def plot(root):
    doc = json.loads((root/'eval/summary.json').read_text())
    audit = json.loads((root/'audit/audit.json').read_text())
    group = doc['hold']['9-16']
    data = sorted([r for r in rows(root/'eval/images.csv') if r['stage']=='9-16'],
                  key=lambda r:-float(r['delta']))
    max_train = audit['reverse']['fit']['proxy_max']
    top = max(audit['stages']['all']['totals']['hard']['by_key'].items(),key=lambda a:a[1])[0]
    name, coord = top.split('/')
    bad = [r for r in rows(root/'audit/reverse.csv') if r['fold']=='hold' and r['selected']=='1'
           and r['name']==name and r['coord']==coord]
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-'
    fp = FontProperties(fname=font+'Regular.ttc')
    bold = FontProperties(fname=font+'Bold.ttc')
    ink, subtle, grid = '#19314b','#496178','#DFE8ED'
    teal, dblue, red = '#00786e','#2c6393','#b44520'
    fig = plt.figure(figsize=(13.25,6.9),facecolor='white')
    def msg(x,y,text,sz=11,b=False,c=ink):
        fig.text(x,y,text,fontsize=sz,fontproperties=bold if b else fp,color=c)
    msg(.052,.909,'困难负样本训练降低了错误代价，后半程有害动作仍有 43 次',18,True)
    msg(.052,.849,f"第 9～16 步  /  平均单步收益  {group['ce_gain']:+.2f}  →  {group['hard_gain']:+.2f}     "
        f"有害动作  {group['ce_harm']}  →  {group['hard_harm']} 次     错误撤销  {group['ce_bad_undo']}  →  {group['hard_bad_undo']} 次",11.5,c=subtle)
    a = fig.add_axes([.119,.252,.335,.415])
    b = fig.add_axes([.582,.252,.352,.415])
    for ax in (a,b):
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0,labelcolor=ink,pad=5,labelsize=9.5)
    msg(.052,.763,'第 9～16 步的逐图收益变化',13,True)
    msg(.052,.714,'相对同池分类基线，正值表示改善。',10.5,c=subtle)
    ys = np.arange(7,-1,-1)
    vs = np.array([float(r['delta']) for r in data])
    a.grid(axis='x',color=grid)
    a.axvline(0,color=subtle,lw=1)
    for y,v in zip(ys,vs):
        color=teal if v>0 else red if v<0 else subtle
        a.hlines(y,0,v,lw=3,color=color)
        a.scatter(v,y,s=32,color=color,zorder=3)
        a.text(v+(1.4 if v>=0 else -1.4),y,f'{v:+.2f}' if v else '0',
               ha='left' if v>=0 else 'right',va='center',color=color,fontsize=10)
    a.set_yticks(ys,[Path(r['name']).stem for r in data])
    a.set_xlim(-21,40)
    a.set_ylim(-.6,7.6)
    a.set_xticks([-10,0,10,20,30])
    a.set_xlabel('平均单步收益差',fontproperties=fp,color=subtle,labelpad=6)
    msg(.554,.763,f'{Path(name).stem} 的同一系数出现 {len(bad)} 次错误撤销',13,True)
    msg(.554,.714,f'仅展示选中该系数的状态。虚线为训练集反向动作的最高估计收益（{max_train:+.2f}）。',10,c=subtle)
    steps = np.array([int(r['step']) for r in bad])
    predicted = np.array([float(r['proxy_gain']) for r in bad])
    actual = np.array([float(r['gain']) for r in bad])
    b.grid(axis='y',color=grid)
    b.axhline(0,color=subtle,lw=.8)
    b.vlines(steps,actual,predicted,lw=1.8,color='#afc4d4')
    b.axhline(max_train,color=subtle,lw=1.1,ls=(0,(3,3)))
    b.scatter(steps,predicted,color=dblue,s=34,label='零重建估计收益',zorder=3)
    b.scatter(steps,actual,color=red,s=34,label='实测收益',zorder=3)
    b.set_xlim(3.35,16.65)
    b.set_ylim(-88,140)
    b.set_xticks(np.arange(4,17))
    b.set_yticks([-75,-50,-25,0,25,50,75,100])
    b.set_xlabel('教师轮次',fontproperties=fp,color=subtle,labelpad=6)
    b.legend(loc='upper left',prop=fp,frameon=False,ncol=2,handlelength=1,borderpad=.1)
    msg(.052,.083,'每一步都从固定 Z 状态出发。收益为目标函数下降量，越高越好。右图的估计值由学生输入计算，实测值来自候选重建与完整上下文码率估值。',10,c=subtle)
    fig.savefig(root/'comparison.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    plot(p.parse_args().root)
