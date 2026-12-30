"""Z small teacher study. Distinct units for one-step reward and actual output."""
from draw_core import *
import sys
def draw(dest=None):
    fig=plt.figure(figsize=(14.4,8.2),facecolor='white')
    def text(x,y,s,size=11,color=ink,strong=False,**kw):
        return fig.text(x,y,s,fontproperties=bold if strong else normal,fontsize=size,color=color,**kw)
    text(.05,.919,'跟着 Z 做对一步，能否改善整张图？',22,ink,True)
    text(.05,.856,'相同 16 张训练图、223 个父状态、280 次更新。左图复现单步诊断，右图让同一模型按自己的动作运行，并交付真实文件。',12,muted)
    pairs=[('pilot','直接映射 Z'),('align','同池分类'),('dense','密集分数'),('hard','困难负样本')]
    colors=['#6B80A6','#B96241','#3985B3',teal]
    text(.05,.766,'固定父状态的单步收益（Z 代价下降）',14,ink,True)
    text(.535,.766,'自主运行相对解析规则的增益差（dB）',14,ink,True)
    a=fig.add_axes([.176,.267,.285,.43])
    b=fig.add_axes([.553,.267,.35,.43])
    for ax in (a,b):
        axes(ax)
        ax.grid(axis='x',alpha=.8,color='#DDE6ED')
        ax.set_yticks([])
        ax.set_ylim(-.55,3.65)
        ax.axvline(0,color='#94A6B4',lw=1.3)
    a.set_xlim(-15,23);a.set_xticks([-10,0,10,20])
    data=[]
    for i,(kind,name) in enumerate(pairs):
        k=f'Z{i+6:02}';y=3-i;c=colors[i]
        label(a,-.446,y,k+'  '+name,11,ink,True,va='center',transform=a.get_yaxis_transform())
        fit=read(ROOT/'zfits'/kind/'fit.json')
        for j,(v,d) in enumerate([(fit['fixed_avg'],.143),(fit['late_avg'],-.143)]):
            a.barh(y+d,v,.21,color=c,alpha=1 if j==0 else .45,zorder=3)
            label(a,v+np.sign(v)*.62,y+d,f'{v:+.2f}',9.7,ink,True,va='center',ha='left' if v>=0 else 'right')
        m=compare(load('Z05','hold')[1],load(k,'hold')[1])
        data.append(m)
        b.plot([m['lo'],m['hi']],[y,y],lw=2.8,c=c,solid_capstyle='round')
        b.scatter(m['delta'],y,color=c,s=105,edgecolors='white',zorder=4)
        label(b,1.05,y,'{delta:+.3f}'.format(**m),11,ink,True,va='center',transform=b.get_yaxis_transform())
    b.set_xlim(min(d['lo'] for d in data)-.12,max(.38,max(d['hi'] for d in data)+.09))
    text(.05,.175,'深色为全部 128 步，浅色为后半 64 步。',11,muted)
    text(.535,.175,'64 张开发图。横线为按图配对重采样的 95% 区间。',11,muted)
    fig.add_artist(plt.Line2D([.05,.95],[.135,.135],transform=fig.transFigure,color='#DEE8ED',linewidth=1.2))
    text(.05,.073,'固定状态由教师提供。学生自主运行时，8 张原留出图中仅有 10 至 12 个状态落在与 Z 一致的初始前缀内。',11,ink,True)
    fig.savefig(dest or ROOT/'z_closed.png',dpi=85 if dest else 145,facecolor='white')
    plt.close(fig)
if __name__=='__main__':draw(*sys.argv[1:])

