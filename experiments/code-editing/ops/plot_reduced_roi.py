"""Static publication plot from verified, paired ROI-only encodings."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MultipleLocator


LABELS={'zero':'零次合成','ref':'逐轮观测并终检','one':'只实测初始误差',
        'two':'初始与轮间各一次','three':'初始及第 1、3 轮后',
        'three_blocks':'分三段 8、16、8 步','four':'每轮开始前实测',
        'one_joint':'仅首次，联合预测','two_at1':'初始与第 1 轮后',
        'two_at3':'初始与第 3 轮后','adapt25':'零次或一次（上四分位）',
        'adapt50':'零次或一次（中位数）'}
ORDER=['zero','adapt25','adapt50','one','one_joint','two','two_at1','two_at3',
       'three','three_blocks','four','ref']
COLORS={'S24':'#995017','R2':'#235fa5','R4':'#087263'}
TEXT='#182c39'
MUTE='#4e6372'


def plot(src,dest,font):
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.hashsalt':'ftic-roi',
                         'font.size':10,'text.color':TEXT,'axes.edgecolor':'none'})
    f=FontProperties(fname=font)
    with src.open(encoding='utf-8-sig') as stream:
        rows=[r for r in csv.DictReader(stream) if r['method']!='L']
    assert all(int(r['images'])==664 for r in rows)
    def key(row):
        tag=row['method'].split('_roi_')[1]
        return 'zero' if tag.startswith('zero_') else tag
    rows.sort(key=lambda r:(list(COLORS).index(r['policy']),ORDER.index(key(r))))
    n=len(rows)
    H=3.1+n*.415
    fig=plt.figure(figsize=(14.2,H),facecolor='white')
    left=.04
    fig.text(left,1-.49/H,'编码端重建次数与小目标保真度',fontproperties=f,fontsize=22)
    fig.text(left,1-.85/H,'NUDT-SIRST  ·  664 张  /  FTIC-L  /  单图真实文件不超过 L  /  不设全图误差门槛',
             fontsize=12,fontproperties=f,color=MUTE)
    base=1.02/H
    height=1-2.78/H
    # Use independent scales with shared row positions for counts, PSNR and time.
    axes=[]
    for x,w,title,xmax,step in [
            (left,.242,'策略与实测时刻',1,None),(.296,.163,'平均重建次数',5,1),
            (.535,.208,'真值目标增益（dB）',6,1),(.823,.108,'编码时间（ms）',None,100)]:
        ax=fig.add_axes([x,base,w,height])
        axes.append(ax)
        ax.set_ylim(n-.5,-.5)
        ax.set_yticks([])
        ax.text(0,1+.17/(height*H),title,fontsize=12,fontproperties=f,
                transform=ax.transAxes,ha='left')
        if step is None:
            ax.set_axis_off()
            continue
        ax.set_xlim(0,xmax or max(300,100*((int(max(float(r['mean_ms']) for r in rows))+99)//100)))
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#dbe3e8',lw=.75)
        ax.tick_params(axis='x',length=0,pad=7,colors=MUTE)
    names,calls,gain,speed=axes
    for i,r in enumerate(rows):
        tag=key(r)
        p=r['policy']
        color=COLORS[p]
        first=i==0 or p!=rows[i-1]['policy']
        if first:
            for ax in axes:
                ax.axhline(i-.5,color='#b4c2ca',lw=.85,clip_on=False)
            names.text(0,i,p,ha='left',va='center',color=color,weight='bold',fontsize=12)
        label=LABELS[tag]
        if tag=='two' and p=='R4':
            label='初始与第 2 轮后'
        names.text(.175,i,label,ha='left',va='center',fontsize=10.9,fontproperties=f)
        for ax,col,fmt in [(calls,'mean_gs','.2f'),(gain,'gain_dB','+.3f'),(speed,'mean_ms','.1f')]:
            val=float(r[col])
            if col=='gain_dB':
                ax.hlines(i,float(r[col+'_lo95']),float(r[col+'_hi95']),color=color,lw=1.9)
                ax.scatter(val,i,s=33,marker='s' if tag=='ref' else 'o',
                           color=color,edgecolor='white',lw=.6,zorder=4)
            else:
                ax.barh(i,val,.30,color=color if col=='mean_gs' else '#748896')
            ax.text(1.04,i,format(val,fmt),ha='left',va='center',
                    transform=ax.get_yaxis_transform(),fontsize=10.2)
    fig.text(left,.26/H,'横线为按图配对重采样 5,000 次的 95% 区间。方点为逐轮实测参照。编码计时含实际试编码，使用缓存检测掩码，接收端解码另计。',
             color=MUTE,fontproperties=f,fontsize=10.8)
    for ext in ('svg','png'):
        fig.savefig(dest.with_suffix('.'+ext),dpi=165,
                    metadata={'Date':None} if ext=='svg' else {})
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path)
    p.add_argument('destination',type=Path)
    p.add_argument('--font',type=Path,default=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'))
    a=p.parse_args()
    plot(a.summary,a.destination,a.font)
