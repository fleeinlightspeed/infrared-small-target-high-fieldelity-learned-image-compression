"""Static scientific figures for the predeclared R4 comparisons."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator,PercentFormatter
import numpy as np


PAPER='#ffffff'
INK='#122b3a'
MUTED='#496270'
GRID='#d9e2e5'
BLUE='#205897'
DARK='#087568'
RED='#aa4136'
AMBER='#ae5a12'
NAMES={'A1':'当前块奖励','A2':'逐块标准化再累计','A3':'先累计再标准化，γ = 0.9',
       'A4':'先累计再标准化，γ = 1','B3':'联合训练变化估计器','B1':'一次真实初始观测'}
ORDER=list(NAMES)


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(fig,path):
    for ext in ('png','svg'):
        fig.savefig(path.with_suffix('.'+ext),dpi=165,facecolor=PAPER,
                    metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)


def txt(ax,x,y,label,size=12,**kw):
    ax.text(x,y,label,fontproperties=FONT,fontsize=size,**kw)


def grid(ax,axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color=GRID,linewidth=.7)
    ax.tick_params(axis='both',colors=MUTED,length=0,pad=6)
    for side in ax.spines.values():
        side.set_visible(False)


def paired(data,out):
    p=data/'testAB-report'
    rows=read(p/'comparisons.csv')
    selected=read(data/'chooseAB/selection.csv')
    epochs={x['name']:int(x['chosen']) for x in selected}
    methods={r['method']:r for r in rows if r['reference']==('B0' if r['method']=='B1' else 'A0')}
    assert set(methods)==set(ORDER)
    assert all(int(m['images'])==664 for m in methods.values())
    winner=json.loads((data/'chooseAB/selection.json').read_text())['winner']
    fig=plt.figure(figsize=(13.55,6.3))
    txt(fig,.038,.913,'R4 分段训练后，相同重建次数下的质量变化',21)
    txt(fig,.038,.853,'664 张历史测试图   /   零次组对比 A0，一次组对比 B0   /   右侧数值为配对差，正值表示改善',12,color=MUTED)
    positions=[0,1,2,3,4.15,5.55]
    left=fig.add_axes([.038,.207,.283,.535])
    left.set_axis_off()
    axes=[left]
    for x in [.335,.676]:
        axes.append(fig.add_axes([x,.207,.229,.535]))
    for ax,t in zip(axes,['训练方法与所选轮次','真值目标像素（dB）','微小目标等权（dB）']):
        ax.set_ylim(6.15,-.58)
        ax.set_yticks([])
        txt(ax,0,1.045,t,12.5,transform=ax.transAxes)
    for k,y in zip(ORDER,positions):
        label=k+(' / B2' if k==winner else '')
        left.text(0,y,label,va='center',fontweight='bold',color=BLUE if k==winner else INK,fontsize=11.4)
        txt(left,.216,y,NAMES[k],11,va='center')
        left.text(.975,y,'E'+str(epochs[k]),va='center',ha='right',color=MUTED,fontsize=10)
    for ax,key in zip(axes[1:],['delta_dB','small_delta_dB']):
        grid(ax,'x')
        domain=max(abs(float(r[key+suffix])) for r in methods.values() for suffix in ('_lo','_hi',''))
        ax.set_xlim(-domain*1.10,domain*1.10)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.axvline(0,color=MUTED,lw=.95,zorder=2)
        for k,y in zip(ORDER,positions):
            r=methods[k]
            val,lo,hi=(float(r[key+s]) for s in ('','_lo','_hi'))
            color=RED if hi<0 else DARK if lo>0 else BLUE
            ax.plot([lo,hi],[y,y],color=color,lw=1.9,solid_capstyle='round')
            ax.scatter(val,y,color=color,s=47,marker='D' if k==winner else 'o',zorder=3)
            ax.text(1.065,y,f'{val:+.3f}',transform=ax.get_yaxis_transform(),va='center',fontsize=11,color=color)
    for a in axes:
        a.axhline(4.84,color=GRID,lw=1.05)
    txt(fig,.038,.081,'横线为按图配对重采样 5,000 次的 95% 区间。菱形表示由 64 张开发图选出的 B2。训练只用一个随机种子。',10.8,color=MUTED)
    txt(fig,.038,.034,'微小目标为面积不超过 16 像素的 368 个连通目标。各项比较共享同一批图，未对多重比较作校正。',10.8,color=MUTED)
    save(fig,out/'paired-effects')


def curves(data,out):
    fig=plt.figure(figsize=(13.6,7.4))
    txt(fig,.043,.921,'各轮在 64 张开发图上的表现',21)
    txt(fig,.043,.863,'相对于同一方法第 0 轮的 PSNR 变化（dB）   /   实心圆为第 1 至 10 轮中按真值目标像素选出的轮次',12,color=MUTED)
    datasets={k:read(data/'checks'/k/'epochs.csv') for k in ORDER}
    for v in datasets.values():
        assert [int(t['epoch']) for t in v]==list(range(11))
    colors=[BLUE,AMBER]
    series=[('hold_gain','真值目标像素'),('hold_small','微小目标等权')]
    for j,(_,label) in enumerate(series):
        fig.text(.051+j*.165,.05,'━━',color=colors[j],fontsize=14)
        txt(fig,.09+j*.165,.05,label,11,color=colors[j])
    for i,k in enumerate(ORDER):
        x=.062+(i%3)*.318
        y=.53-(i//3)*.358
        ax=fig.add_axes([x,y,.263,.237])
        grid(ax,'y')
        ax.axhline(0,color=MUTED,lw=.8)
        d=datasets[k]
        best=max(range(1,11),key=lambda t:float(d[t]['hold_gain']))
        for j,(column,_) in enumerate(series):
            v=np.array([float(r[column]) for r in d])
            delta=v-v[0]
            ax.plot(range(11),delta,color=colors[j],lw=1.85,ls='-' if not j else '--')
            if not j:
                ax.scatter(best,delta[best],s=42,color=BLUE,zorder=3)
        ax.set_xlim(-.2,10.2)
        ax.set_xticks(np.arange(0,11,2))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.margins(y=.15)
        txt(ax,0,1.095,k+'    '+NAMES[k],11.5,transform=ax.transAxes)
        ax.text(1.,1.095,'E'+str(best),color=MUTED,fontsize=10,ha='right',transform=ax.transAxes)
    txt(fig,.441,.05,'横轴为训练轮次，纵轴范围按各组数据调整。单图均已进行实际编码和回读。',10.7,color=MUTED)
    save(fig,out/'training-curves')


def anchors(data,out):
    rows=read(data/'anchorAB-report/anchors.csv')
    fig=plt.figure(figsize=(12.5,5.9))
    txt(fig,.042,.908,'相同整数修改下，初始观测与变化估计对残差误差的影响',19)
    txt(fig,.042,.846,'80 张开发图中走满四块的图   /   误差为真值目标上的残差预测平方误差，除以相同图像的 L 目标误差',11,color=MUTED)
    styles=[('estimated','A0',BLUE,'o','估计起点，原变化网络'),
            ('estimated','B3',AMBER,'s','估计起点，B3 变化网络'),
            ('observed','A0',BLUE,'o','真实起点，原变化网络'),
            ('observed','B3',AMBER,'s','真实起点，B3 变化网络')]
    ymax=0
    axes=[]
    for j,k in enumerate(['A0','B3']):
        ax=fig.add_axes([.083+.48*j,.268,.374,.451])
        grid(ax,'y')
        axes.append(ax)
        for ori,ref,c,mark,title in styles:
            a=sorted([r for r in rows if r['sample']=='all_four' and r['region']=='gt' and
                      r['branch']==k and r['origin']==ori and r['refiner']==ref],key=lambda v:int(v['block']))
            assert len(a)==4 and len(set(r['images'] for r in a))==1
            v=np.array([float(r['total']) for r in a])
            ymax=max(ymax,v.max())
            ax.plot(np.arange(1,5),v,marker=mark,label=title,color=c,lw=2,ms=6,
                    markerfacecolor=c if ori=='estimated' else PAPER,
                    ls='-' if ori=='estimated' else '--')
        txt(ax,0,1.085,k+' 固定轨迹（'+a[0]['images']+' 张）',12.5,transform=ax.transAxes)
        ax.set_xticks([1,2,3,4])
        ax.set_xlabel('修改块序号',fontproperties=FONT,color=MUTED,labelpad=7,fontsize=10.5)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    for ax in axes:
        ax.set_ylim(0,ymax*1.12)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,prop=FONT,ncol=4,bbox_to_anchor=(.5,.092),loc='center',frameon=False)
    txt(fig,.042,.018,'真实起点只用于事后分析。这里固定了所有动作，不能直接把误差变化解释为重新编码的质量变化。',10.4,color=MUTED)
    save(fig,out/'fixed-anchors')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--font',default='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    a=p.parse_args()
    FONT=FontProperties(fname=a.font)
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.hashsalt':'ftic-grpo',
                         'font.size':10,'text.color':INK,'axes.edgecolor':'none'})
    dest=a.out or a.data
    dest.mkdir(exist_ok=True,parents=True)
    for fn in (paired,curves,anchors):
        fn(a.data,dest)
