"""Render the predeclared holdout score and edit coverage audit (no model changes)."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def build(folder, out):
    with (folder/'hold.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    stats=json.loads((folder/'summary.json').read_text())
    hold=stats['hold']
    assert len(rows)==hold['images']==8
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fp=FontProperties(fname=font)
    bold=FontProperties(fname=font.replace('Regular','Bold'))
    ink='#192f47'
    pale='#e1e8ec'
    teal='#087d76'
    orange='#bf531d'
    fig=plt.figure(figsize=(12,6.8),facecolor='white')
    fig.text(.047,.917,'Z 动作预实验   /   8 张留出图的单步决策',fontproperties=bold,fontsize=20,color=ink)
    fig.text(.047,.856,'每轮从 Z 的当前状态重新决策。收益越大越好，0 表示不修改。',fontproperties=fp,fontsize=12,color='#486174')
    a=fig.add_axes([.075,.225,.33,.48])
    b=fig.add_axes([.565,.225,.395,.48])
    for ax in [a,b]:
        for edge in ax.spines.values(): edge.set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,labelcolor=ink,labelsize=10)
    a.set_title('教师编辑的可达性与模仿命中率',loc='left',fontproperties=bold,fontsize=13,color=ink,pad=19)
    groups=['1-4','5-8','9-16']
    xx=np.arange(3)
    for n,(key,c,title) in enumerate([('coverage','#95acbe','候选覆盖'),('student_edit_top5','#4e8294','前五命中'),('student_edit_top1',teal,'首选命中')]):
        vals=[100*stats['hold_'+g][key] for g in groups]
        bars=a.bar(xx+(n-1)*.255,vals,width=.235,color=c,label=title)
        a.bar_label(bars,labels=[f'{x:.0f}' for x in vals],padding=2,color=ink,fontsize=9)
    a.set_xticks(xx,['1–4','5–8','9–16'])
    a.set_ylim(0,110)
    a.set_yticks([0,25,50,75,100],['0','25%','50%','75%','100%'])
    a.set_xlabel('搜索轮次',fontproperties=fp,color=ink,labelpad=6)
    a.grid(axis='y',color=pale)
    a.legend(prop=fp,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,ncol=3,handlelength=1.0,columnspacing=1)
    b.set_title('每张图的平均单步收益',loc='left',fontproperties=bold,fontsize=13,color=ink,pad=19)
    y=np.arange(len(rows))[::-1]
    vals=lambda col:np.array([float(r[col]) for r in rows])
    for k in y:
        b.axhline(k,color=pale,lw=.7,zorder=0)
    b.axvline(0,color='#95acbe',lw=1)
    b.hlines(y,vals('student_gain'),vals('proxy_gain'),lw=2,color='#b8c4cd')
    for k,label,c,mark in [('oracle','池内最优','#486174','|'),('proxy_gain','直接估值',orange,'D'),('student_gain','学生',teal,'o')]:
        b.scatter(vals(k),y,s=95 if mark=='|' else 50,marker=mark,color=c,label=label,zorder=3)
    b.set_yticks(y,[r['name'].split('.')[0] for r in rows])
    b.set_ylim(-.65,7.65)
    b.grid(axis='x',color=pale)
    b.legend(prop=fp,loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,ncol=3)
    fig.text(.047,.039,'左图按 Z 实际接受的编辑统计，候选缺失计未命中。右图按 Z 目标函数的下降量计，包含不修改选项。',fontproperties=fp,fontsize=10,color='#486174')
    fig.savefig(out,dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    build(a.folder,a.out)
