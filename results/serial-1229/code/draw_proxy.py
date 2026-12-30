"""Fixed 6,400-step learning histories and measured quality effects."""
from draw_core import *
import json,sys
from matplotlib.lines import Line2D
def plot(split='hold',dest=None):
    groups=[('G01','继承 Gain','E00'),('G02','冻结 Split','G01'),('G03','再加辅助损失','G02'),
            ('G04','再解冻锚点','G03'),('G05','从零 Gain','G01'),('G06','从零 Latent','G05')]
    colors=[teal,'#4D6286','#947BC1','#C49731',coral,'#2872BC']
    fig=plt.figure(figsize=(14.7,8),facecolor='white')
    def text(x,y,s,size=11,color=ink,strong=False,**kw):
        return fig.text(x,y,s,fontproperties=bold if strong else normal,fontsize=size,color=color,**kw)
    text(.046,.922,'起始误差预测器，哪些训练值得保留？',22,ink,True)
    splitname='64 张开发' if split=='hold' else '664 张历史测试'
    text(.046,.865,'训练使用相同的 583 张图、10 个增强视图和 6,400 次更新。右侧用'+splitname+'图逐张编码、解码。',12,muted)
    def target(k):return k if split=='hold' else ('E01' if k=='E00' else 'C'+k)
    a=fig.add_axes([.078,.247,.373,.476]);axes(a)
    text(.045,.781,'检测区相对均方误差，越低越好',14,ink,True)
    text(.523,.781,'只改变一项或一条路线后的文件增益差（dB）',14,ink,True)
    intervals=[]
    for i,(arm,desc,ref) in enumerate(groups):
        log=[json.loads(j) for j in (ROOT/'runs'/arm/'fit/learning.jsonl').read_text().splitlines() if json.loads(j)['step']>=400]
        assert log[-1]['step']==6400
        x=[r['step'] for r in log];y=[r['core'][0] for r in log]
        a.plot(x,y,c=colors[i],lw=2.25,ls='--' if i in [2,5] else '-',label=arm+' '+desc)
        a.scatter([6400],y[-1:],s=35,edgecolor='white',zorder=5,color=colors[i])
        u,v=target(arm),target(ref)
        m=compare(load(v,split)[1],load(u,split)[1])
        intervals.append(m)
    a.set_xticks([400,1600,3200,4800,6400]);a.set_xlim(250,6650);a.set_ylim(.42,max(.80,a.get_ylim()[1]+.06))
    a.legend(frameon=False,loc='upper right',ncol=2,prop=FontProperties(fname=normal.get_file(),size=9),handlelength=1.5,columnspacing=1.3)
    a.set_xlabel('训练步数',fontproperties=normal,color=muted)
    b=fig.add_axes([.670,.247,.245,.476]);axes(b)
    lim=max(abs(d[c]) for c in ('lo','hi') for d in intervals)*1.1
    lim=max(lim,.45)
    b.set_xlim(-lim,lim);b.set_ylim(-.55,5.5);b.set_yticks([]);b.grid(axis='x',alpha=.7)
    b.axvline(0,lw=1.3,c='#8698AB')
    for i,d in enumerate(intervals):
        arm,desc,ref=groups[i]
        y=5-i
        label(b,-.61,y,f'{arm} − {ref}',11,ink,True,va='center',transform=b.get_yaxis_transform())
        b.plot([d['lo'],d['hi']],[y,y],lw=2.5,c=colors[i],solid_capstyle='round')
        b.scatter(d['delta'],y,s=77,c=colors[i],zorder=4,edgecolors='white')
        label(b,1.02,y,'{delta:+.3f}'.format(**d),11,ink,True,va='center',transform=b.get_yaxis_transform())
    text(.045,.111,'左图从第 400 步开始，检测区域使用预测掩码。右图按 GT 目标计算，横线是按图配对的 95% 重采样区间。',11,muted)
    text(.045,.061,'E00 是原先的标定 Gain。G01 至 G04 均继承 Latent，所以相同步数没有消除其预训练成本。每个配置仅一个种子。',11,muted)
    fig.savefig(dest or ROOT/('prediction_'+split+'.png'),dpi=80 if dest else 145,facecolor='white')
    plt.close(fig)
if __name__=='__main__':plot(*sys.argv[1:])
