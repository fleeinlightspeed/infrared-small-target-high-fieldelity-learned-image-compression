"""Visual summary of paired comparisons on the same eight development images."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('root',type=Path)
p.add_argument('--output',type=Path)
p.add_argument('--fonts',type=Path,default=Path('/usr/share/fonts/opentype/noto'))
a=p.parse_args()
with (a.root/'eval/images.csv').open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if r['stage']=='late']
rows.sort(key=lambda r:float(r['A_accuracy'])-float(r['B_accuracy']))
assert len(rows)==8
s=json.loads((a.root/'eval/summary.json').read_text())
late=s['stages']['late']
contrast=s['paired']['late']
font=lambda bold:FontProperties(fname=str(a.fonts/('NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc')))
navy,gray,teal,light,red,bg='#102F43','#4F6376','#00766A','#DCE6E9','#AD4526','#F8FAFA'
fig=plt.figure(figsize=(13.4,8.1),facecolor=bg)
def txt(x,y,t,n=12,color=navy,bold=False,align='left'):
    fig.text(x,y,t,ha=align,va='center',fontproperties=font(bold),fontsize=n,color=color)
def line(x1,x2,y):
    fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,c=light,lw=1.3))
txt(.046,.943,'换入真实父残差后，8 张图的方向判对率都提高了',22,navy,True)
txt(.046,.886,'第 9–16 步    /    64 个固定 Z 决策    /    每步 144 个相同候选    /    共 9,216 项',11,gray)
for x,clr,title in [(.667,gray,'A  预测残差'),(.817,teal,'B  真实残差')]:
    fig.add_artist(Line2D([x],[.887],transform=fig.transFigure,marker='o',
                   markersize=7,markerfacecolor=bg if clr==gray else clr,markeredgecolor=clr,markeredgewidth=1.7))
    txt(x+.014,.886,title,11,clr,True)
line(.046,.954,.848)
for panel,(left,width,metric,title,ticks,xlim) in enumerate([
    (.130,.292,'accuracy','候选失真方向判对率',[55,65,75,85,95],(53,97)),
    (.577,.292,'actor_gain','冻结学生的平均单步收益',[-40,-20,0,20,40,60],(-43,67))]):
    key=lambda g:g+'_accuracy' if panel==0 else 'actor_'+g+'_gain'
    mul=1 if panel else 100
    vals=[mul*late[key(g)] for g in 'AB']
    fmt=lambda x:f'{x:+.2f}'.replace('-','−') if panel else f'{x:.2f}%'
    txt(left,.797,title,13,navy,True)
    txt(left,.740,fmt(vals[0])+'   →   '+fmt(vals[1]),19,teal,True)
    c=contrast['B-A_'+metric]
    txt(left,.686,('配对变化  ' + f"{c['mean']*mul:+.2f}"+(' 个百分点' if not panel else '')+
       f"    95% 区间 [{mul*c['lo']:+.2f}, {mul*c['hi']:+.2f}]"),10,gray)
    ax=fig.add_axes([left,.195,width,.46],facecolor=bg)
    ax.set_ylim(7.55,-.55)
    ax.set_xlim(*xlim)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(ticks,labels=[str(t)+('' if panel else '%') for t in ticks])
    ax.set_yticks([])
    ax.tick_params(axis='x',length=0,pad=7,labelsize=10,colors=gray)
    for t in ticks:
        ax.axvline(t,color=light if t else '#9AADB2',lw=1.15 if t else 1.6,zorder=0)
    for y,r in enumerate(rows):
        v0,v1=[float(r[key(g)])*mul for g in 'AB']
        yf=.195+.46*(7.55-y)/8.10
        if not panel:
            txt(.046,yf,Path(r['name']).stem,11,navy,True)
        worse=v1<v0
        ax.plot([v0,v1],[y,y],color='#E7B8A7' if worse else '#8BC7BC',lw=3.7,zorder=1)
        ax.scatter([v0],[y],s=59,facecolors=bg,edgecolors=gray,linewidths=1.6,zorder=2)
        ax.scatter([v1],[y],s=58,facecolors=teal,edgecolors=bg,linewidths=.85,zorder=3)
        txt(left+width+.071,yf,f'{v1-v0:+.2f}'.replace('-','−'),11,red if worse else teal,True,'right')
line(.046,.954,.123)
txt(.046,.085,'每行右侧为 B 减 A。收益按含码率惩罚的 Z 目标计算，正值代表改善。7 张图的选择收益提高，000247 下降。',10.5,navy)
txt(.046,.045,'区间按图配对重采样 5,000 次。8 张图均曾用于开发。这里固定教师路径，未测量学生自主运行后的文件质量。',10,gray)
fig.savefig(a.output or a.root/'late.png',dpi=160,facecolor=bg)
plt.close(fig)
