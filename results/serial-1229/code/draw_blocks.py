"""Matched development results for the block count, update and decision budget."""
from draw_core import *
from matplotlib.lines import Line2D
fig=plt.figure(figsize=(13.5,7.4),facecolor='white')
def words(x,y,s,size=11,color=ink,strong=False,**kw):
    return fig.text(x,y,s,fontproperties=bold if strong else normal,fontsize=size,color=color,**kw)
words(.045,.924,'为什么相同的 32 步，分块效果不同？',22,strong=True)
words(.045,.860,'同一动作权重和起始预测　/　64 张开发图　/　实际解码　/　编码端重建 0 次',12,muted)
a=fig.add_axes([.083,.27,.365,.46])
b=fig.add_axes([.572,.27,.371,.46])
for ax in (a,b):
    axes(ax)
    ax.set_xlim(-.29,2.29)
    ax.set_xticks([0,1,2],['1 × 32','2 × 16','4 × 8'],fontsize=12)
    ax.tick_params(axis='y',labelsize=10)
title(a,'01  目标 PSNR 增益（dB）')
title(b,'02  启用 Delta 时，每图决策和保留修改数')
a.set_ylim(1.03,1.84)
b.set_ylim(0,28)
for ids,c,name,sign in [(['I02','I03','E00'],teal,'使用 Delta',1),(['I07','I06','E03'],coral,'只用局部响应',-1)]:
    v=[gain(i) for i in ids]
    a.plot(range(3),v,color=c,lw=2.3,marker='o' if sign==1 else 'D',ms=7,zorder=3)
    for i,r in enumerate(v):
        label(a,i,r+sign*(.048 if i!=1 else -.052),f'{r:+.3f}',11,c,True,ha='center',va='center')
    a.plot([],[],color=c,label=name,lw=2.4)
a.legend(loc='upper left',prop=normal,frameon=False,ncol=1)
b.set_yticks(range(0,29,7))
for pos,field,c,name in [(-.14,'choices','#8DA3B5','执行决策'),(.14,'edits',teal,'最终修改')]:
    heights=[met(k)[field] for k in ['I02','I03','E00']]
    b.bar(np.arange(3)+pos,heights,width=.251,label=name,color=c)
    for x,h in enumerate(heights):
        label(b,x+pos,h+.7,f'{h:.1f}',11,ink,True,ha='center')
b.legend(loc='upper left',prop=normal,frameon=False,ncol=2)
words(.046,.137,'固定总预算，1 块改成 4 块时，使用 Delta 的增益增加 0.528 dB，只用局部响应则增加 0.244 dB。',12,ink,True)
words(.046,.078,'每块重新生成候选并调用策略。停止、回退和选取前缀都会使最终修改数少于上限，额外前向有时间代价。',11,muted)
fig.savefig(ROOT/'blocks.png',dpi=137,facecolor='white')
plt.close(fig)
