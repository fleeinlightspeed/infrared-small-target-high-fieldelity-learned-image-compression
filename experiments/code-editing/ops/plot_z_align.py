"""Visual comparison from the frozen state records."""
import argparse,csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
from matplotlib.patches import Patch


def draw(root):
    font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    fp=FontProperties(fname=font)
    bold=FontProperties(fname=font.replace('Regular','Bold'))
    ink='#19314a'
    muted='#46627a'
    light='#c5d3de'
    teal='#007971'
    alert='#b0491c'
    grid='#dfe7ed'
    doc=json.loads((root/'fit/summary.json').read_text())
    with (root/'fit/hold.csv').open(encoding='utf-8-sig') as f:
        data=sorted(csv.DictReader(f),key=lambda r:-float(r['delta']))
    fig=plt.figure(figsize=(12.4,6.45),facecolor='white')
    fig.text(.05,.905,'对齐候选池后，前八步获益，后八步平均仍有损失',fontproperties=bold,fontsize=19,color=ink)
    fig.text(.05,.84,'8 张留出图  /  128 个固定教师状态  /  单步收益为 Z 目标函数的下降量，越高越好',fontproperties=fp,fontsize=11.5,color=muted)
    a=fig.add_axes([.078,.21,.394,.49])
    b=fig.add_axes([.61,.21,.33,.49])
    for ax in (a,b):
        for edge in ax.spines.values():edge.set_visible(False)
        ax.tick_params(length=0,labelcolor=ink,pad=5)
        ax.set_axisbelow(True)
    a.set_title('各阶段平均单步收益',loc='left',fontproperties=bold,color=ink,fontsize=13,pad=15)
    xs=np.arange(3)
    stages=['1-4','5-8','9-16']
    for group,dx,color in [('old',-.18,light),('new',.18,teal)]:
        vals=[doc['hold_'+k][group+'_gain'] for k in stages]
        rect=a.bar(xs+dx,vals,width=.335,color=color)
        a.bar_label(rect,labels=[f'{v:+.1f}' for v in vals],color=ink,padding=4,fontsize=10.5)
    a.axhline(0,color=muted,lw=.8)
    a.set_ylim(-21,69)
    a.grid(axis='y',color=grid)
    a.set_xticks(xs,['1–4','5–8','9–16'])
    a.set_xlabel('搜索轮次',fontproperties=fp,color=muted,labelpad=5)
    a.legend(handles=[Patch(color=light,label='旧标签（24 个候选）'),Patch(color=teal,label='对齐标签（144 个候选）')],frameon=False,prop=fp,
             loc='upper right',borderaxespad=.15)
    b.set_title('逐图变化（对齐后减对齐前）',loc='left',fontproperties=bold,color=ink,fontsize=13,pad=15)
    ys=np.arange(8)[::-1]
    v=np.array([float(r['delta']) for r in data])
    b.grid(axis='x',color=grid)
    b.axvline(0,color=muted,lw=.8)
    b.hlines(ys,0,v,lw=3,color=teal)
    for x,y in zip(v,ys):
        c=teal if x>=0 else alert
        b.scatter(x,y,color=c,s=32,zorder=3)
        b.text(x+2,y,f'{x:+.2f}' if abs(x)>.01 else f'{x:+.3f}',va='center',color=c,fontsize=10)
    b.set_yticks(ys,[r['name'].split('.')[0] for r in data])
    b.set_xlim(-2,82)
    b.set_xticks([0,20,40,60])
    b.set_ylim(-.58,7.58)
    fig.text(.05,.053,'同一状态的配对比较。每一步都从 Z 已到达的状态开始，未测学生独立连续修改后的最终文件质量。',fontproperties=fp,fontsize=10.4,color=muted)
    fig.savefig(root/'comparison.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    draw(p.parse_args().root)
