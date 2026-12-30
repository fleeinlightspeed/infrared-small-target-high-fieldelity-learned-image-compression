"""Generate a compact comparison of paired late-step returns on known Z parents."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('root',type=Path)
p.add_argument('--output',type=Path)
p.add_argument('--fonts',type=Path,default=Path('/usr/share/fonts/opentype/noto'))
a=p.parse_args()
with (a.root/'eval/images.csv').open(encoding='utf-8-sig') as f:
    images=[v for v in csv.DictReader(f) if v['stage']=='late']
images.sort(key=lambda v:float(v['JF_change']),reverse=True)
assert len(images)==8
s=json.loads((a.root/'eval/summary.json').read_text())
late=s['stages']['late']
allsteps=s['stages']['all']
ci=s['paired']['late']['JF']['gain']
navy,gray,teal,light,red,bg='#142F46','#4C6473','#007768','#D5E1E6','#A44323','#F8FAFA'
font=lambda b:FontProperties(fname=str(a.fonts/('NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc')))
fig=plt.figure(figsize=(13.4,8.25),facecolor=bg)
def txt(x,y,t,n=12,color=navy,bold=False,align='left'):
    fig.text(x,y,t,ha=align,va='center',fontproperties=font(bold),fontsize=n,color=color)
def line(x1,x2,y):
    fig.add_artist(Line2D([x1,x2],[y,y],transform=fig.transFigure,c=light,lw=1.3))
def number(x):
    return f'{x:+.2f}'.replace('-','−') if abs(x)>.00001 else '0.00'
def sig(x):
    return red if x<0 else teal if x>0 else gray

txt(.043,.944,'让动作损失更新 SplitProxy，学生的选择有什么变化？',21,navy,True)
txt(.043,.889,'FTIC-L    /    同一批 8 张开发图    /    128 个 Z 决策    /    每步 144 个固定编辑和一次不改选项',11,gray)
line(.043,.957,.85)
txt(.043,.799,'四组的平均单步收益',15,navy,True)
txt(.043,.752,'越高越好，括号内为后半程有害决策次数',10.5,gray)
txt(.043,.682,'策略',11,gray,True)
txt(.31,.682,'全程',11,gray,True,'right')
txt(.472,.682,'第 9–16 步',11,gray,True,'right')
line(.043,.472,.654)
for i,(g,title) in enumerate(zip('ASFJ',['原 GainProxy 学生','只换 SplitProxy','仅训练学生','联合训练两者'])):
    y=.603-.088*i
    txt(.043,y,title,12,navy,g in 'FJ')
    txt(.31,y,number(allsteps[g+'_gain']),13,navy,g in 'FJ','right')
    txt(.472,y,number(late[g+'_gain'])+'  ('+str(late[g+'_harm'])+'/64)',12,navy,g in 'FJ','right')
line(.043,.472,.29)
txt(.043,.232,'联合训练减去仅训练学生',11,gray,True)
txt(.043,.17,number(ci['mean']),21,sig(ci['mean']),True)
txt(.155,.165,'95% 区间  ['+number(ci['lo'])+', '+number(ci['hi'])+']',11,navy)
txt(.55,.799,'后半程每张图的收益变化',15,navy,True)
txt(.55,.752,'同一张图的联合训练减去仅训练学生',10.5,gray)
left,width,bottom,height=.629,.247,.195,.492
ax=fig.add_axes([left,bottom,width,height],facecolor=bg)
ax.set_ylim(7.55,-.55)
changes=[float(v['JF_change']) for v in images]
xmin=min(0.,min(changes))
xmax=max(0.,max(changes))
pad=.06*max(xmax-xmin,1.)
ax.set_xlim(xmin-pad,xmax+pad)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_yticks([])
ax.xaxis.set_major_locator(MaxNLocator(5))
ax.tick_params(axis='x',length=0,pad=6,labelsize=10,colors=gray)
ax.set_axisbelow(True)
ax.grid(axis='x',color=light,lw=1)
ax.axvline(0,color=gray,lw=1.3,zorder=1)
for y,(row,value) in enumerate(zip(images,changes)):
    yf=bottom+height*(7.55-y)/8.10
    txt(.55,yf,Path(row['name']).stem,11,navy)
    ax.barh(y,value,color=sig(value),height=.45,zorder=2)
    if abs(value)<.001:
        ax.scatter([value],[y],color=gray,s=15,zorder=3)
    txt(.955,yf,number(value),11,sig(value),True,'right')
line(.043,.957,.114)
txt(.043,.079,'收益使用含上下文码率惩罚的 Z 目标，本轮不改记零。区间按图配对重采样 5,000 次。',10.5,navy)
txt(.043,.041,'两组均从相同随机初始化训练 280 步，Delta 保持冻结。固定教师路径的结果无法直接换算为最终压缩文件的 PSNR。',10,gray)
fig.savefig(a.output or a.root/'comparison.png',dpi=160,facecolor=bg)
plt.close(fig)
