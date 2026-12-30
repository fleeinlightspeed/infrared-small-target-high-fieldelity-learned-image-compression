"""Render the paired comparisons figure using only tables/contrasts.csv."""
import csv
import os
import tempfile
from pathlib import Path
import argparse
os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"ftic-review-mpl"))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Rectangle

home=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,default=home/'effects.png')
args=ap.parse_args()
def font(bold):
    tag='Bold' if bold else 'Regular'
    p=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-'+tag+'.ttc')
    if not p.exists():
        p=findfont(FontProperties(family=['Noto Sans CJK SC','Microsoft YaHei','PingFang SC'],weight='bold' if bold else 'normal'),fallback_to_default=False)
    return FontProperties(fname=str(p))
regular,heavy=font(False),font(True)
with (home/'tables/contrasts.csv').open(encoding='utf-8-sig') as f:
    rows={(r['before'],r['after']):r for r in csv.DictReader(f) if r['split']=='test664'}
groups=[
 ('01   动作打分和分轮刷新', '旧口径',[
   ('静态打分改为动态打分¹','Static24','S24'),
   ('单轮上限从 24 步增加到 32 步','S24','S32'),
   ('32 步从一轮改为四轮刷新²','S32','R4')]),
 ('02   训练和响应校准各带来多少变化', '旧口径',[
   ('教师初始化后蒸馏  ·  单轮 24 步','Init24','Distill24'),
   ('蒸馏后用对数奖励做 GRPO','Distill24','Log24'),
   ('蒸馏后用线性化奖励做 GRPO','Distill24','S24'),
   ('通道校准改为空间校准  ·  四轮教师','C32','Teacher4'),
   ('逐步教师改为动态学生  ·  四轮','Teacher4','R4')]),
 ('03   R4 的哪些观测最重要', '取消全图 1% 门槛',[
   ('初始残差从预测改为实测  ·  保留 Delta','R4_roi_zero_scaled','R4_roi_one_joint'),
   ('初始实测后用 Delta 替代模板','R4_roi_one','R4_roi_one_joint'),
   ('模板更新时在第二轮后再实测一次','R4_roi_one','R4_roi_two'),
   ('四轮均实测后补末次检查','R4_roi_four','R4_roi_ref')])]
navy='#102E43'; gray='#536B7D'; grid='#D9E3E9'; teal='#047B73'; muted='#8B6544'
fig=plt.figure(figsize=(15.2,10.6),facecolor='white')
ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1520);ax.set_ylim(1060,0);ax.axis('off')
def label(x,y,s,size=13,color=navy,b=False,ha='left'):
    ax.text(x,y,s,fontproperties=heavy if b else regular,fontsize=size,color=color,va='center',ha=ha)
def line(x1,x2,y1,y2,c=grid,w=1):
    ax.plot([x1,x2],[y1,y2],lw=w,color=c,zorder=1)
def px(v):return 723+v*153
label(49,51,'哪些改动提高了红外小目标重建质量？',25,navy,True)
label(51,100,'NUDT-SIRST  ·  664 张相同测试图  ·  汇总真值目标 PSNR  ·  每行只比较两种配置，各行增量不能相加',13,gray)
label(1463,53,'FTIC-L    /    12.26 – 12.28',13,teal,True,'right')
for x,s in [(50,'改动'),(530,'相对 L 的增益（dB）'),(865,'配对增量和 95% 区间'),(1276,'增量'),(1407,'改善图数')]:
    label(x,157,s,12,gray,True,'left' if x==50 else 'center')
for t in [0,1,2,3]:
    label(px(t),187,str(t),10,gray,False,'center')
y=224
for title,scope,items in groups:
    ax.add_patch(Rectangle((39,y-21),1440,42,color='#EDF4F6',lw=0))
    label(52,y,title,14,navy,True)
    label(1460,y,scope,11,gray,False,'right')
    y+=47
    for labeltext,a,b in items:
        r=rows[a,b]; val,lo,hi,pre,post=[float(r[k]) for k in ['delta_dB','lo','hi','gain_before','gain_after']]
        c=teal if lo>0 else muted
        label(53,y,labeltext,12.5)
        label(530,y,f'{pre:.3f}  →  {post:.3f}',12,gray,False,'center')
        for x in [0,1,2,3]:
            line(px(x),px(x),y-24,y+24,grid if x else '#8299A7',0.9)
        line(px(lo),px(hi),y,y,c,2.7)
        for x in (lo,hi):line(px(x),px(x),y-5,y+5,c,1.6)
        ax.scatter([px(val)],[y],color=c,s=78,edgecolor='white',lw=1,zorder=3)
        label(1276,y,f'{val:+.3f}'.replace('-','−'),13.5,c,True,'center')
        label(1407,y,r['better']+' / 664',12,gray,False,'center')
        y+=48
    y+=8
line(43,1478,y-13,y-13)
label(52,y+13,'¹ 静态与动态学生分别训练，动作与停止分数一起变化。   ² 四轮同时刷新真实观测和候选，并改变每轮预算与停点。',11.5,gray)
label(52,y+46,'按图配对重采样 10,000 次。',11.5,gray)
label(284,y+46,'绿色为区间下界高于零',11.5,teal,True)
label(500,y+46,'棕色为区间包含零',11.5,muted,True)
label(1458,y+46,'改善图数按该行改动前后目标平方误差判断',11.5,gray,False,'right')
fig.savefig(args.out,dpi=150,metadata={'Software':'FTIC retrospective'})

