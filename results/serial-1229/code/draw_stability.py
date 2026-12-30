"""Draw the fixed-checkpoint replication and single-stage comparisons from scored streams."""
from draw_core import *
from matplotlib.lines import Line2D
import sys
def make(path=None):
    fig=plt.figure(figsize=(14,8.1),facecolor='white')
    def words(x,y,s,size=11,color=ink,strong=False,**kw):
        return fig.text(x,y,s,fontproperties=bold if strong else normal,fontsize=size,color=color,**kw)
    words(.045,.925,'换了种子，原来的领先还在吗？',22,strong=True)
    words(.045,.867,'64 张开发图逐张解码　 /　各点为目标 PSNR 增益（dB）　 /　小数保留三位',12,muted)
    seed=['1729','2718','3141']
    colors=[coral,teal,'#45629F']
    for j,c in enumerate(colors):
        fig.add_artist(Line2D([.689+j*.096],[.873],transform=fig.transFigure,marker=['o','D','^'][j],color=c,ms=7,lw=0))
        words(.702+j*.096,.866,seed[j],11,c,True)
    left=fig.add_axes([.083,.25,.365,.47])
    right=fig.add_axes([.566,.25,.366,.47])
    groups=[[['D04','V01','V05'],['D08','V02','V06'],['D05','V03','V07'],['D06','V04','V08']],
            [['T01','T05','T06'],['T02','M01','M04'],['U05','M02','M05'],['U15','M03','M06'],['U08','U18','U19']]]
    tags=[['线性 7','对数 7','线性 14','对数 14'],['只模仿','加教师 RL','再蒸馏','再学生 RL','直接 RL']]
    notes=['同一份蒸馏权重，改变奖励和轮数','全程同种子，各阶段都取末轮']
    for ix,ax in enumerate([left,right]):
        axes(ax)
        title(ax,notes[ix])
        ax.set_ylim(1.29,1.8)
        ax.set_yticks(np.arange(1.3,1.801,.1))
        n=len(groups[ix])
        ax.set_xlim(-.5,n-.5)
        ax.set_xticks(range(n));ax.set_xticklabels(tags[ix],fontproperties=normal,fontsize=11)
        if ix==0:ax.axvline(1.5,color='#D2DFE6',ls='--')
        else:ax.axvline(3.5,color='#D2DFE6',ls='--')
        for j,g in enumerate(groups[ix]):
            v=np.array([gain(k) for k in g])
            ax.plot([j-.31,j+.31],[v.mean()]*2,c=ink,lw=2.3,solid_capstyle='round',zorder=3)
            for i,val in enumerate(v):
                ax.scatter(j+(i-1)*.16,val,c=colors[i],marker=['o','D','^'][i],s=55,zorder=4,edgecolor='white',linewidth=.7)
            label(ax,j,1.318,f'{v.mean():+.3f}',11,ink,True,ha='center',va='center')
    words(.045,.127,'深色横线和下方数值为三个种子的均值。左图固定起点，原版由 1729 的线性第 7 轮入选，另两次的领先很小。',11,muted)
    words(.045,.076,'右图前四项依次增加训练阶段，虚线右侧从零进行学生强化学习（RL）。所有分支共用同一残差预测与交付流程。',11,muted)
    fig.savefig(path or ROOT/'stability.png',dpi=155 if path is None else 78)
    plt.close(fig)
if __name__=='__main__':make(*sys.argv[1:])

