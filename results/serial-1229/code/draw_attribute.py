"""Two matched squares. Nodes show levels vs L and edges show switch-on effects."""
from draw_core import *
from matplotlib.patches import FancyBboxPatch
import sys,csv
def draw(split,dest=None):
    def data(name):
        with (ROOT/f'attribution_{name}_{split}.csv').open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    edges=data('edges');path=data('path')
    ls={(r['first'],r['second']):float(r['gain']) for r in edges}
    ref=path[-1]['second']
    fig=plt.figure(figsize=(14,8.25),facecolor='white')
    a=fig.add_axes([0,0,1,1]);a.axis('off');a.set_xlim(0,1);a.set_ylim(0,1)
    def t(x,y,s,size=11,color=ink,strong=False,ha='left'):
        return label(a,x,y,s,size,color,strong,va='center',ha=ha)
    t(.048,.92,'从解析规则走到完整 R4，哪一步改变了收益？',22,ink,True)
    t(.048,.852,('开发集 64 张' if split=='hold' else '历史测试 664 张')+
      '　 /　零重建、4 × 8、同一初始误差估计与逐图字节上限　 /　框内为相对 L 的目标增益，箭头为同图差值（dB）',11.5,muted)
    def square(left,codes,title):
        t(left,.766,title,14.3,ink,True)
        centers=[(left+.077,.631),(left+.334,.631),(left+.077,.372),(left+.334,.372)]
        for j,(key,point) in enumerate(zip(codes,centers)):
            x,y=point
            fill='#ebf3f5' if j!=3 else '#d4efeb'
            bg=FancyBboxPatch((x-.0735,y-.071),.147,.142,boxstyle='round,pad=0.004,rounding_size=.011',
                                  edgecolor='none',facecolor=fill)
            a.add_patch(bg)
            t(x,y+.038,['规则','规则 + Delta','动作网络','动作网络 + Delta'][j],11,muted,False,'center')
            t(x,y-.001,f"{met(key,split)['gain']:+.3f}",18,teal if j==3 else ink,True,'center')
            t(x,y-.044,key,9.5,muted,False,'center')
        for i,j in [(0,1),(0,2),(1,3),(2,3)]:
            x,y=centers[i];u,v=centers[j]
            horizontal=y==v
            if horizontal: x+=.084;u-=.084
            else:y-=.082;v+=.082
            val=ls[codes[i],codes[j]]
            col=teal if val>=0 else coral
            a.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.8,color=col,shrinkA=0,shrinkB=0,mutation_scale=12))
            t((x+u)/2+(0 if horizontal else .011),(v+y)/2+(.027 if horizontal else 0),
              f'{val:+.3f}',11,col,True,'center' if horizontal else 'left')
    low=[r['first'] for r in edges if r['feature']=='point']
    high=[r['second'] for r in edges if r['feature']=='point']
    square(.048,low,'01　关闭位置分支，保留通道响应')
    square(.539,high,'02　启用位置分支，保留通道响应')
    a.axvline(.495,.29,.79,color='#d7e2eb')
    a.axhline(.238,.048,.951,color='#d7e2eb')
    rec=path[3];share=path[2]
    t(.048,.18,f"启用位置分支后，从 {rec['first']} 同时换上动作网络和 Delta 到 {ref}，变化为 {float(rec['gain']):+.3f} dB，95% 区间 [{float(rec['lo']):+.3f}, {float(rec['hi']):+.3f}]。",12.5,ink,True)
    t(.048,.117,f"以 L 为起点，{share['second']} 已实现 {ref} 目标平方误差净降幅的 {float(share['share']):.1%}，配对区间为 {float(share['share_lo']):.1%} 至 {float(share['share_hi']):.1%}。",11,muted)
    t(.048,.068,'所有格子都用了学习得到的初始误差和通道校准。横向只改变 Delta，纵向只替换动作打分。位置分支的影响可在两栏的对应格之间比较。',10.7,muted)
    fig.savefig(dest or ROOT/f'attribution_{split}.png',dpi=88 if dest else 150,facecolor='white')
    plt.close(fig)
if __name__=='__main__':draw(*sys.argv[1:])
