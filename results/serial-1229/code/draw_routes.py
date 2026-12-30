"""Route-level delivery comparison, without ranking or selecting seeds."""
from draw_core import *
import csv,sys
def draw(split,dest=None):
    assert split in ('hold','test')
    m=[r for r in csv.DictReader((ROOT/('routes_'+split+'.csv')).open(encoding='utf-8-sig'))]
    names=['规则，不用 Delta','只做逐步模仿','直接 GRPO','原流程，固定末轮','直接 GRPO 延长','单块，24 步','两块，32 步','两块，去 Delta']
    assert [r['route'] for r in m]==['rule','bc','direct','whole','long','s24','r2','r2_plain']
    ref='E00' if split=='hold' else 'E01'
    baseline=met(ref,split)
    fig=plt.figure(figsize=(15.1,8.9),facecolor='white')
    def text(x,y,s,size=11,color=ink,strong=False,**kw):
        return fig.text(x,y,s,fontproperties=bold if strong else normal,fontsize=size,color=color,**kw)
    text(.048,.917,'哪些简化可以保留原版的目标增益？',22,ink,True)
    text(.048,.861,('64 张开发图' if split=='hold' else '664 张历史测试图')+
        f'　|　原版 {ref} 为 {baseline["gain"]:+.3f} dB，{baseline["ms"]:.0f} ms/图。所有路线均逐图限长，编码端零次重建，接收端按原格式真实解码。',12,muted)
    for pos,h in zip([.048,.24,.344,.426,.728,.83,.927],
                     ['配置','动作更新','增益','相对原版的差与 95% 区间（dB）','配对差','耗时 ms','变差图数']):
        text(pos,.766,h,11,ink,True,ha='left' if pos in (.048,.426) else 'right')
    a=fig.add_axes([.426,.228,.236,.49])
    axes(a);a.grid(axis='x',color='#DEE8ED');a.set_yticks([]);a.set_ylim(-.53,7.75)
    scale_min=min(-.25,min(float(x['joint_lo']) for x in m)-.035)
    scale_max=max(.10,max(float(x['joint_hi']) for x in m)+.025)
    a.set_xlim(scale_min,scale_max)
    a.axvline(0,c='#8A9BA8',lw=1.15)
    a.axvline(-.1,c=coral,ls='--',lw=1.25)
    for v in np.arange(6.5,-.25,-1):
        y=a.get_position().y0+a.get_position().height*(v+.53)/8.28
        fig.add_artist(plt.Line2D([.048,.927],[y,y],transform=fig.transFigure,color='#C3D0D8' if v==2.5 else '#EAF0F4',lw=1.4 if v==2.5 else .8,zorder=0))
    for i,r in enumerate(m):
        v=7-i
        y=a.get_position().y0+a.get_position().height*(v+.53)/8.28
        c=teal if i in (0,1,2) else '#536886' if i<5 else '#256E9C'
        text(.048,y,names[i],11.7,c,True,va='center')
        text(.24,y,'{:,}'.format(int(r['updates'])),11,muted,ha='right',va='center')
        for key,pos,fmt in [('gain',.344,'+.3f'),('delta',.728,'+.3f'),('ms',.83,'.0f'),('worse_L',.927,'.1f' if int(r['seeds'])>1 else '.0f')]:
            text(pos,y,format(float(r[key]),fmt),11.5,ink,key in ('gain','delta'),va='center',ha='right')
        a.plot([float(r['joint_lo']),float(r['joint_hi'])],[v,v],lw=1.3,c='#93A6B4',solid_capstyle='round')
        a.plot([float(r['lo']),float(r['hi'])],[v,v],lw=3.6,c=c,solid_capstyle='round')
        a.scatter(float(r['delta']),v,c=c,edgecolors='white',s=78,zorder=4)
    text(.048,.117,'红虚线是暂设的 −0.10 dB 工程界线。粗线为按图配对的区间，细线为八项同时区间。变差图数按同一张图的 L 计算。',11,muted)
    text(.048,.066,'模仿、直接 GRPO、原流程固定末轮和延长训练汇报三种子的均值。其余使用固定权重。动作更新不含预训练、损失测量和缓存成本。',11,muted)
    fig.savefig(dest or ROOT/('routes_'+split+'.png'),dpi=80 if dest else 145,facecolor='white')
    plt.close(fig)
if __name__=='__main__':draw(*sys.argv[1:])

