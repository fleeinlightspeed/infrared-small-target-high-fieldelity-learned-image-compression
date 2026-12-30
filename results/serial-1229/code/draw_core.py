"""Rebuild the fixed-factor overview directly from verified per-arm metrics."""
from report import ROOT,read,load,compare
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MultipleLocator
normal=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
bold=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc')
ink='#12283B'; muted='#435A6B'; teal='#056F71'; coral='#B94A28'; grey='#ADBDCB'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.unicode_minus':False})
def label(ax,x,y,s,size=11,color=ink,weight=False,**kw):
    return ax.text(x,y,s,fontsize=size,color=color,fontproperties=bold if weight else normal,**kw)
def met(k,split='hold'):return read(ROOT/'runs'/k/split/'verified.json')['metrics']
def gain(k):return met(k)['gain']
def axes(ax):
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(width=0,labelcolor=muted,pad=5)
    ax.grid(axis='y',color='#DEE8ED',lw=.8,zorder=0)
    ax.set_axisbelow(True)
def title(ax,s):
    label(ax,0,1.09,s,14,ink,True,transform=ax.transAxes)
def plot():
    fig=plt.figure(figsize=(14,8),facecolor='white')
    fig.text(.05,.925,'零重建增益来自哪些步骤？',fontproperties=bold,fontsize=23,color=ink)
    fig.text(.05,.867,'同一批 64 张开发图  /  每张实际编码并解码  /  每图字节不超过 L  /  数字为目标 PSNR 增益（dB）',
             fontproperties=normal,fontsize=12,color=muted)
    a=fig.add_axes([.075,.21,.24,.535])
    b=fig.add_axes([.4,.21,.235,.535])
    c=fig.add_axes([.722,.21,.235,.535])
    for ax in (a,b,c):axes(ax)
    title(a,'01  动作分数要随状态更新')
    title(b,'02  Delta 的效果取决于策略')
    title(c,'03  奖励差异受轮次影响')
    levels=['D09','D10','D11','E00']
    heights=[gain(k) for k in levels]
    a.bar(np.arange(4),heights,.62,color=[grey,grey,teal,teal],zorder=3)
    a.axhline(0,color=muted,lw=.9)
    a.set_xticks(np.arange(4),['都关','只留停止','只留动作','都留'],fontproperties=normal,fontsize=10)
    a.set_ylim(-.13,2.04)
    a.yaxis.set_major_locator(MultipleLocator(.5))
    for i,v in enumerate(heights):
        label(a,i,max(v,0)+.045,f'{v:+.3f}',11,ink,True,ha='center')
    def lines(ax,pairs,ticks,lower,upper,offsets):
        ax.set_xlim(-.32,1.32);ax.set_ylim(lower,upper)
        ax.set_xticks([0,1],ticks,fontproperties=normal,fontsize=11)
        ax.yaxis.set_major_locator(MultipleLocator(.1))
        for j,(name,k,m,col) in enumerate(pairs):
            y=[gain(k),gain(m)]
            ax.plot([0,1],y,lw=2.7,marker='o',ms=8,color=col,zorder=3)
            for u in (0,1):
                label(ax,u,y[u]+offsets[j][u],f'{y[u]:+.3f}',10,col,True,ha='center',va='center')
            ax.plot([.04+.5*j,.1+.5*j],[.95,.95],transform=ax.transAxes,lw=3,color=col)
            label(ax,.13+.50*j,.95,name,10,col,True,va='center',transform=ax.transAxes)
    lines(b,[('学习策略','E03','E00',teal),('手工规则','E04','E02',coral)],['无 Delta','有 Delta'],1.34,1.87,
          [[-.038,.037],[.036,-.038]])
    lines(c,[('线性奖励','D04','D05',teal),('对数奖励','D08','D06',coral)],['第 7 轮','第 14 轮'],1.30,1.87,
          [[.04,.041],[-.041,-.041]])
    fig.text(.05,.101,'左图只关闭动态项，保留合法性检查、停止头截距与最终停点选择。右图固定相同的初值、样本和随机种子 1729。',
             fontsize=10.5,color=muted,fontproperties=normal)
    fig.text(.05,.055,'第 7 轮由原线性奖励分支选出。折线只连接两个实测点。开发集用于筛选，区间、其他种子和 664 张核验另列。',
             fontsize=10.5,color=muted,fontproperties=normal)
    fig.savefig(ROOT/'core.png',dpi=170,facecolor='white')
    plt.close(fig)
if __name__=='__main__':plot()

