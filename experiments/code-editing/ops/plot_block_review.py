"""Visualize the held-out 2 x 2 intervention on actual delivered files."""
import argparse
from pathlib import Path
import plot_block_grpo as chart
from plot_block_grpo import plt, FontProperties, read, save, txt, grid, INK, MUTED, DARK, BLUE, GRID


def draw(data,dest):
    records=read(data/'pipeline-report/contrasts.csv')
    vals={r['method']:float(r['gain_dB']) for r in read(data/'pipeline-report/summary.csv')}
    recs={(r['reference'],r['method']):r for r in records}
    labels=[('打分与停点','ZZ','ZO'),('打分与停点','OZ','OO'),('候选生成','ZZ','OZ'),
            ('候选生成','ZO','OO'),('两个环节','ZZ','OO')]
    fig=plt.figure(figsize=(12.55,5.84))
    txt(fig,.041,.897,'初始观测对 R4 目标质量的影响',21)
    txt(fig,.041,.825,'64 张开发图  /  冻结策略  /  Z 为估计残差，O 为一次真实初始重建  /  第一位决定候选，第二位决定打分与停点',11.6,color=MUTED)
    left=fig.add_axes([.042,.232,.415,.477])
    left.set_axis_off()
    right=fig.add_axes([.48,.232,.332,.477])
    grid(right,'x')
    right.set_xlim(-.55,2.18)
    right.set_xticks([-.5,0,.5,1,1.5,2])
    right.axvline(0,color=MUTED,lw=.95)
    right.set_yticks([])
    for ax in (left,right):
        ax.set_ylim(5.59,-.54)
        for y in (1.76,4.10):
            ax.axhline(y,color=GRID,lw=.95)
    for x,s in ((0,'替换环节'),(.328,'配置'),(.648,'相对 L 的增益（dB）')):
        txt(left,x,1.055,s,11.25,transform=left.transAxes,color=MUTED)
    txt(right,0,1.055,'替换后的变化（dB）',11.25,transform=right.transAxes,color=MUTED)
    txt(right,1.045,1.055,'配对差与 95% 区间',11.25,transform=right.transAxes,color=MUTED)
    for i,((name,a,b),y) in enumerate(zip(labels,[0,1.10,2.38,3.48,4.91])):
        rec=recs[a,b]
        d,lo,hi=[float(rec['delta_dB'+s]) for s in ('','_lo','_hi')]
        assert abs(d-vals[b]+vals[a])<1e-8
        color=DARK if i<2 else BLUE if i==4 else MUTED
        txt(left,0,y,name,11.5,va='center',color=color)
        for x,s in ((.328,f'{a}  →  {b}'),(.648,f'{vals[a]:.3f}  →  {vals[b]:.3f}')):
            left.text(x,y,s,fontsize=11,va='center',color=INK)
        right.plot([lo,hi],[y,y],color=color,lw=2,solid_capstyle='round')
        right.scatter(d,y,marker='D' if i==4 else 'o',s=44,color=color,zorder=4)
        right.text(1.045,y,f'{d:+.3f}  [{lo:+.2f}, {hi:+.2f}]',va='center',
                   color=color,transform=right.get_yaxis_transform(),fontsize=10.4)
    txt(fig,.041,.092,'横线为按图配对重采样 5,000 次的 95% 区间。所有文件均独立解码，且未超过各自 L 的实际字节数。',10.4,color=MUTED)
    txt(fig,.041,.038,'交叉配置仍需要一次真实初始重建。四组均未使用中途像素重建。对照结果只用于定位误差来源。',10.4,color=MUTED)
    save(fig,dest/'crossed-observation')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--font',default='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    a=p.parse_args()
    chart.FONT=FontProperties(fname=a.font)
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.hashsalt':'ftic-review',
                         'font.size':10,'text.color':INK,'axes.edgecolor':'none'})
    draw(a.data,a.data)
