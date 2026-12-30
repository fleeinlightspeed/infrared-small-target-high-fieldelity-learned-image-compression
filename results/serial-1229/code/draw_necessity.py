"""Plot only the eight declared contrasts. Regenerate data with necessity.py first."""
from report import ROOT
from draw_core import normal,bold,ink,muted,teal,coral,plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import csv,math

def plot():
    with (ROOT/'necessary_hold.csv').open(encoding='utf-8-sig') as file:
        data=list(csv.DictReader(file))
    info=[
        ('M07','关闭动作分数的状态修正'),
        ('M07','关闭停止分数的状态修正'),
        ('G05','单段 Gain 训练步数加倍'),
        ('X06','中途重置优化器与学习率'),
        ('X07','首段由 Gain 换成 Latent'),
        ('M07','增量标签由新学生自采'),
        ('X09','再换成单段训练的 Gain'),
        ('X10','再去掉增量预测 Delta')]
    assert len(data)==len(info)==8
    for i,(r,(parent,_)) in enumerate(zip(data,info)):
        assert r['arm']==f'X{i+4:02d}' and r['parent']==parent
    low=math.floor((min(float(v['joint_lo']) for v in data)-.035)/.2)
    high=math.ceil((max(float(v['joint_hi']) for v in data)+.035)/.2)
    fig=plt.figure(figsize=(14,7.5),facecolor='white')
    def txt(x,y,t,c=ink,s=12,w=False,h='left'):
        fig.text(x,y,t,fontproperties=bold if w else normal,fontsize=s,color=c,ha=h,va='center')
    def line(x0,x1,y,c='#dce6ec',w=.85):
        fig.add_artist(Line2D([x0,x1],[y,y],transform=fig.transFigure,lw=w,color=c))
    txt(.036,.939,'逐步简化训练，哪些改动影响交付质量',ink,21,True)
    txt(.036,.877,'64 张开发图   /   91 个目标   /   单一学生种子   /   编码端零次图像合成   /   逐图真实文件限长',muted,12)
    first=.742;pitch=.072
    for x,t,h in [(.036,'条件','left'),(.097,'相对参照的改动','left'),(.334,'参照','left'),(.444,'增益','right'),(.514,'差值','right'),(.548,'差值及 95% 区间（dB）','left')]:
        txt(x,.814,t,muted,11.5,True,h)
    ax=fig.add_axes([.55,first-7.5*pitch,.415,8*pitch])
    for e in ax.spines.values():e.set_visible(False)
    ax.set_xlim(low*.2,high*.2);ax.set_ylim(-.5,7.5)
    ax.set_xticks([i*.2 for i in range(low,high+1)])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:+.1f}' if abs(x)>.01 else '0'))
    ax.tick_params(axis='both',length=0,labelsize=10,colors=muted,pad=6)
    ax.set_yticks([])
    for t in range(low,high+1):
        ax.axvline(t*.2,color='#dce6ec' if t else '#798EA2',lw=.75 if t else 1.1,zorder=0)
    ax.axvline(-.1,color='#b35c23',linestyle=(0,(3,3)),lw=1.15)
    for j in (-.5,1.5,4.5,7.5):
        line(.036,.966,first-j*pitch)
    for j,(r,(p,title)) in enumerate(zip(data,info)):
        c=(coral if r['decision']=='costly' else teal if r['decision']=='passes' else '#3d5f88')
        y=first-j*pitch
        txt(.036,y,r['arm'],ink,12,True);txt(.097,y,title);txt(.334,y,p,muted)
        diff=float(r['delta'])
        txt(.444,y,format(float(r['gain']),'+.3f'),ink,12,False,'right')
        txt(.514,y,format(diff,'+.3f'),c,12,True,'right')
        for k,w,opacity in [('joint_',1.3,.80),('',4.3,1)]:
            ax.plot([float(r[k+'lo']),float(r[k+'hi'])],[7-j]*2,lw=w,color=c,zorder=2,alpha=opacity,solid_capstyle='round')
        ax.scatter(diff,7-j,s=66,edgecolors='white',linewidths=1,facecolor=c,zorder=3)
    txt(.036,.103,'增益相对同图原始 L。差值为本行减参照，越靠右越好。粗线为单项区间，细线为八项同时区间。',muted,11)
    txt(.036,.053,'橙色虚线为暂定的最大可接受损失 −0.10 dB。区间只反映图像波动。各行参照不同，不能把全部差值相加。',muted,11)
    fig.savefig(ROOT/'necessity.png',dpi=156,facecolor='white')
    plt.close(fig)
if __name__=='__main__':plot()
