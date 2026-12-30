"""Draw a fixed-state comparison figure from CPU replay summaries."""
from pathlib import Path
import json
import csv
import argparse
import os
import tempfile
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'ftic-z-plot'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

def font(b):
    tag='Bold' if b else 'Regular'
    file=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-'+tag+'.ttc')
    return FontProperties(fname=str(file)) if file.exists() else FontProperties(family='Noto Sans CJK SC',weight='bold' if b else 'normal')
regular,bold=map(font,[False,True])
p=argparse.ArgumentParser()
p.add_argument('folder',type=Path)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
meta=json.loads((a.folder/'summary.json').read_text())
with (a.folder/'images.csv').open(encoding='utf-8-sig') as f:
    late={ (r['name'],r['arm']):float(r['gain']) for r in csv.DictReader(f) if r['span']=='late' }
def val(k,g):
    return next(r['gain'] for r in meta['summary'] if r['span']==k and r['arm']==g)
delta=next(r for r in meta['paired_gain'] if r['span']=='late' and r['contrast']=='B-A')
cost=meta['timing']['residual_16']
def fmt(v):
    return f'{v:+.2f}'.replace('-','−') if v else '0.00'
fig=plt.figure(figsize=(14,7.9),facecolor='white')
ax=fig.add_axes([0,0,1,1])
ax.set_xlim(0,1400)
ax.set_ylim(790,0)
ax.axis('off')
ink='#142f49'
gray='#53697A'
line='#dde6ec'
teal='#00776F'
gold='#AD4C24'
blue='#255D96'
def label(x,y,s,size=12,c=ink,b=False,ha='left'):
    ax.text(x,y,s,fontsize=size,color=c,fontproperties=bold if b else regular,va='center',ha=ha)
def rule(x,y,xx,yy,c=line,w=1):
    ax.plot([x,xx],[y,yy],color=c,linewidth=w,zorder=0)
def box(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none'))
label(49,51,'每一步重跑 GainProxy，选出的动作更好吗？',23,ink,True)
label(50,99,'8 张开发图   /   128 个固定 Z 父状态   /   相同学生和候选池   /   纵向比较同一阶段的平均单步收益，越高越好',13,gray)
rule(47,135,1354,135)
label(48,178,'后半程的平均收益仍为负',16,ink,True)
label(730,178,'第 9～16 步，每张图的平均变化',16,ink,True)
label(49,218,'正值表示所选动作改善了 Z 目标，单位与 dB 无关。',11.5,gray)
label(730,218,'逐步完整预测 B 减去原方案 A，按差值排序。',11.5,gray)
for x,txt in zip([303,445,583],['1～4 步','5～8 步','9～16 步']):
    label(x,277,txt,12.5,gray,False,'center')
for j,(g,text,col) in enumerate([('A','A   初始预测 + Delta',blue),('B','B   逐步完整预测',teal),('C','C   真实残差参照',gray)]):
    y=333+64*j
    box(47,y-29,607,58,['#EDF3FA','#E4F4F1','#F3F6F7'][j])
    label(62,y,text,12.6,col,True)
    for x,stage in zip([303,445,583],['early','mid','late']):
        v=val(stage,g)
        label(x,y,fmt(v),14.5,gold if v<0 else col,True,'center')
label(48,543,'B 相对 A 的后半程差值',12.5,gray)
label(48,591,fmt(delta['mean']),23,gold,True)
label(161,593,'配对 95% 区间  ['+fmt(delta['lo'])+', '+fmt(delta['hi'])+']',12.5,gray)
rule(685,167,685,628)
positions=sorted([(late[name,'B']-late[name,'A'],name) for name in meta['images']])
x0=1090
rule(x0,254,x0,616,'#a8b9c2',1.2)
for j,(v,name) in enumerate(positions):
    y=278+45*j
    label(730,y,name[:-4],12.5)
    col=teal if v>0 else gold if v<0 else gray
    xx=x0+v*10.5
    box(min(x0,xx),y-9,max(1,abs(xx-x0)),18,col)
    label(1343,y,fmt(v),12.5,col,True,'right')
box(47,656,1306,62,'#edf3f7')
label(67,687,'16 步残差模块估算耗时',13,ink,True)
label(348,687,'A  %.2f ms     →     B  %.2f ms     ·     %.2f 倍'%(cost['A_ms'],cost['B_ms'],cost['B_ms']/cost['A_ms']),13,teal,True)
label(1330,687,'RTX 4090    /    不含上下文更新与编码',11.5,gray,False,'right')
label(49,754,'每步由原 Z 推进。误差区间按图配对重采样 10,000 次。C 仅用于诊断，未测学生自主轨迹或最终码流。',11.5,gray)
fig.savefig(a.out,dpi=150,metadata={'Software':'FTIC-L frozen comparison'})

