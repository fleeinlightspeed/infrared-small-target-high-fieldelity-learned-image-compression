"""Draw controlled measured-observation diagnostics using the verified gains and per-image call counts."""
from draw_core import *
from matplotlib.lines import Line2D
def plot():
    fig=plt.figure(figsize=(13.2,7.4),facecolor='white')
    def words(x,y,s,size=11,color=ink,strong=False,**kw):
        return fig.text(x,y,s,fontproperties=bold if strong else normal,fontsize=size,color=color,**kw)
    words(.045,.927,'实测放在哪里最有用？',22,strong=True)
    words(.045,.864,'同一批 64 张开发图　/　真实码流相对 L 的目标 PSNR 增益（dB）　/　固定 R4，最多 4 × 8 步',12,muted)
    order=['E00','O07','O01','O06','O02','O08','O03','O09','O04','O10','O05']
    tags=['全程预测，编码端不重建','仅第 2 块后','仅起点','起点和最终检查','仅起点','起点和第 1 块后','起点和第 2 块后','起点和第 3 块后','起点和第 1、3 块后','起点和第 1、2、3 块后','全程实测，含最终候选']
    y=np.arange(len(order),dtype=float)[::-1]
    y[:4]+=.6
    ax=fig.add_axes([.269,.19,.485,.548])
    axes(ax)
    ax.grid(False)
    ax.grid(axis='x',color='#DEE8ED',lw=.8,zorder=0)
    ax.set_xlim(0,5.04)
    ax.set_xticks([0,1,2,3,4])
    ax.set_ylim(-.62,11.45)
    ax.set_yticks([])
    label(ax,-.46,1.055,'实测位置',12,ink,True,transform=ax.transAxes)
    label(ax,.0,1.055,'目标提升',12,ink,True,transform=ax.transAxes)
    label(ax,1.09,1.055,'平均重建次数',12,ink,True,transform=ax.transAxes,ha='center')
    label(ax,1.31,1.055,'编码耗时',12,ink,True,transform=ax.transAxes,ha='center')
    for ix,(height,k,text) in enumerate(zip(y,order,tags)):
        m=met(k);v=m['gain']
        color=coral if ix<4 else teal
        ax.barh(height,v,height=.56,color=color,alpha=1 if k in ('E00','O01','O03','O05') else .69)
        label(ax,-.12,height,text,11,ink,k in ('E00','O01','O03','O05'),ha='right',va='center')
        label(ax,v+.065,height,f'{v:+.3f}',10.5,ink,True,va='center')
        label(ax,5.51,height,f"{m['synth']:.2f}",11,muted,ha='center',va='center')
        label(ax,6.60,height,f"{m['ms']:.0f} ms",11,muted,ha='center',va='center')
    ax.axhline(6.8,-.45,1.39,color='#D2DDE1',lw=.85,clip_on=False)
    words(.046,.085,'橙色组用 Delta 估计变化，绿色组不使用 Delta。中途重建会同时影响后续动作与可选停点。提前停止时，实际调用会减少。',11,muted)
    fig.savefig(ROOT/'observed.png',dpi=135,facecolor='white')
    plt.close(fig)
if __name__=='__main__':plot()
