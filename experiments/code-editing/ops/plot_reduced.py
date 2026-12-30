"""Static, publication-ready operating-point comparison. Input is analyze_reduced.py output."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def draw(source,output,dpi=190):
    with source.open(encoding='utf-8-sig') as f:
        rows = {r['method']:r for r in csv.DictReader(f)}
    regular = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    if Path(regular).exists():
        plt.rcParams['font.family']=FontProperties(fname=regular).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'svg.fonttype':'path','font.size':10})
    colors = ['#123B52','#00776B','#B15A18','#685297']
    labels = [('S24','S24 原版',0),('S24_initial','S24 仅首次',1),
              ('R2','R2 原版',0),('R2_initial_1','R2 首次 + 第 1 轮后',1),
              ('R4','R4 原版',0),('R4_endpoints_13','R4 第 1、3 轮后刷新 + 终检',2),
              ('R4_endpoints_2','R4 第 2 轮后刷新 + 终检',2),
              ('R4_initial_123','R4 第 1、2、3 轮后刷新',1),
              ('R4_initial_13','R4 第 1、3 轮后刷新',1),
              ('R4_initial_2','R4 第 2 轮后刷新',1),('R4_initial','R4 仅首次',1),
              ('S24_zero','S24 模板估计',3),('S24_proxy','S24 学习估计',3),
              ('R2_proxy','R2 学习估计',3),('R4_proxy','R4 学习估计',3)]
    labels = [v for v in labels if v[0] in rows]
    base = rows['L']
    ink = '#172F42'
    soft = '#50677B'
    fig = plt.figure(figsize=(14,9.4),facecolor='white')
    def text(x,y,s,sz=10,c=ink,weight='normal',ha='left'):
        fig.text(x,y,s,fontsize=sz,color=c,weight=weight,ha=ha,va='center')
    text(.045,.947,'减少编码端重建后，小目标质量与编码时间如何变化？',20,ink,'bold')
    text(.045,.9,f"FTIC-L   /   NUDT-SIRST   ·   {base['n']} 张图   ·   原始 L 目标 PSNR {float(base['target_dB']):.3f} dB   ·   RTX 4090   ·   每张图的最终字节数均不超过 L",11,soft)
    for x,txt,t in [(.045,'原版',0),(.154,'保留末端检查',2),(.324,'省略末端检查',1),(.487,'零次真实重建',3)]:
        text(x,.852,'●',13,colors[t])
        text(x+.018,.852,txt,10,soft)
    columns = [(.045,'方法'),(.275,'平均重建 / 次'),(.427,'目标 PSNR 增益 / dB'),(.698,'编码耗时 / ms'),(.852,'退化图数'),(.928,'超限图数')]
    for x,s in columns:
        text(x,.797,s,11,ink,'bold')
    y0,y1 = .165,.767
    positions = []
    y = 0
    for key,label,style in labels:
        if key in ('R2','R4','S24_zero'):
            y += .37
        positions.append(y)
        y += 1
    scale = (y1-y0)/y
    axes = []
    gmax = np.ceil(max(float(r['hi95']) for r in rows.values()))
    tmax = np.ceil(max(float(r['mean_ms']) for r in rows.values())/50)*50
    for left,width,maximum,ticks in [(.275,.099,5,[0,2.5,5]),
                              (.427,.201,gmax,np.arange(0,gmax+.1,1 if gmax<=5 else 2)),
                              (.698,.093,tmax,[0,tmax/2,tmax])]:
        ax = fig.add_axes([left,y0,width,y1-y0])
        ax.set_xlim(0,maximum)
        ax.set_ylim(y-.5,-.5)
        ax.set_yticks([])
        ax.set_xticks(ticks,[f'{t:g}' for t in ticks])
        ax.tick_params(length=0,labelsize=8.5,colors=soft,pad=6)
        for s in ax.spines.values():s.set_visible(False)
        ax.grid(axis='x',color='#DFE8ED',linewidth=.7)
        ax.set_axisbelow(True)
        axes.append(ax)
    for pos,(k,label,t) in zip(positions,labels):
        r = rows[k]
        color = colors[t]
        v = y1-(pos+.5)*scale
        if k in ('R2','R4','S24_zero'):
            yy = v+.685*scale
            fig.add_artist(plt.Line2D([.045,.97],[yy,yy],color='#D4DFE5',linewidth=.8,
                                      transform=fig.transFigure))
        text(.045,v,label,10.1,color,'bold' if t==0 else 'normal')
        g,d,ms = [float(r[j]) for j in ('mean_gs','gain_dB','mean_ms')]
        axes[0].barh(pos,g,height=.28,color=color)
        text(.407,v,f'{g:.2f}',10,color,ha='right')
        axes[1].plot([float(r['lo95']),float(r['hi95'])],[pos,pos],color=color,lw=1.6)
        axes[1].scatter([d],[pos],color=color,s=34,zorder=4)
        text(.672,v,f'{d:+.3f}',10.2,color,'bold',ha='right')
        axes[2].barh(pos,ms,height=.28,color=color)
        text(.831,v,f'{ms:.1f}',10,ink,ha='right')
        text(.891,v,r['worse'],10,ink,ha='right')
        text(.965,v,r['full_limit_violations'],10,ink,ha='right')
    text(.045,.092,'增益按全部 GT 目标像素汇总。横线为按图配对重采样 5,000 次的 95% 区间。退化指单图 GT 目标平方误差高于 L，超限指全图平方误差超过 L 的 1.01 倍。',9.4,soft)
    text(.045,.054,'非零重建均含初始观测。计时包括实际编码，使用缓存检测结果、CUDA Graph 和单图熵缓存，不含事后解码核验。零次版本仍需计算亮度误差估计。',9.4,soft)
    fig.savefig(output.with_suffix('.png'),dpi=dpi)
    fig.savefig(output.with_suffix('.svg'))
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    draw(a.source,a.output)
