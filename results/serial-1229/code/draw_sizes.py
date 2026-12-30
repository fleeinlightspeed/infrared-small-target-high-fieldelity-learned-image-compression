"""Descriptive paired intervals on small vs larger labeled target components."""
import csv,sys
from draw_core import *
from matplotlib.patches import Rectangle
def draw(dest=None):
    data={(r['route'],r['area']):r for r in csv.DictReader((ROOT/'risk/target_size_routes.csv').open(encoding='utf-8-sig'))}
    titles=['原版 R4','去掉 Delta','四块各 6 步','两块各 16 步','两块，不用 Delta','单块 24 步','规则 + Delta','规则，不用 Delta','逐步模仿','直接 GRPO','原流程固定末轮','直接 GRPO 延长']
    keys=['original','no_delta','r4_24','r2','r2_plain','s24','rule_delta','rule','bc','direct','whole','long']
    fig=plt.figure(figsize=(13.9,9.2),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    def tx(x,y,s,size=11,c=ink,b=False,ha='left'):label(ax,x,y,s,size,c,b,va='center',ha=ha)
    tx(.046,.93,'总体接近，最小的目标还原得怎样？',22,ink,True)
    tx(.046,.871,'历史测试 664 张   /   同一张图的所有目标一起重采样   /   数字为相对 L 的增益，横线为对原版 R4 的差值与配对区间（dB）',11.5,muted)
    mid=[.407,.787]
    for x,name in zip(mid,['面积 ≤ 16 像素   ·   368 个目标','面积 > 16 像素   ·   577 个目标']):tx(x,.802,name,14,ink,True,'center')
    def loc(j,v):return mid[j]+.052+(v+.4)*.204
    for j in range(2):
        for v in [-1,-.5,0,.1]:
            x=loc(j,v);ax.plot([x,x],[.191,.742],lw=1,color='#718d9e' if v==0 else '#e4ecf2',zorder=2)
            tx(x,.167,'0' if v==0 else f'{v:+.1f}',9.6,muted,False,'center')
        tx(mid[j]-.109,.755,'增益',10,muted,True,'right')
        tx(mid[j]+.040,.755,'相对原版的差',10,muted,True,'center')
    tx(.046,.755,'执行方案',10,muted,True)
    for i,k in enumerate(keys):
        y=.711-i*.0437-(i>=6)*.011-(i>=8)*.011
        if i==0:ax.add_patch(Rectangle((.04,y-.019),.918,.039,facecolor='#e9f2f4',edgecolor='none'))
        if i in (6,8):ax.plot([.042,.957],[y+.029,y+.029],c='#d0e0e7',lw=1)
        tx(.046,y,titles[i],11.2,ink,i==0)
        for j,a in enumerate(['small_le16','larger_gt16']):
            r=data[k,a];left,right,pt=[float(r[v]) for v in ('lo_delta','hi_delta','delta')]
            c=teal if j==0 else '#536a8e'
            if k=='original':c=ink
            tx(mid[j]-.109,y,f'{float(r["gain"]):+.3f}',11,c,True,'right')
            ax.plot([loc(j,left),loc(j,right)],[y,y],c=c,lw=2.0,solid_capstyle='round',zorder=4)
            ax.scatter(loc(j,pt),y,s=47,edgecolor='white',linewidth=.8,c=c,zorder=5)
    tx(.046,.11,'组内把目标平方误差相加，再计算 dB。多目标图可能同时进入左右两组。末四行取三个训练种子的均值，其余均使用固定权重。',10.8,muted)
    tx(.046,.065,'补充分析使用现有交付记录。95% 区间只反映图像波动，未作多重校正。分组没有用于选择权重、分配动作或判断是否回退。',10.8,muted)
    fig.savefig(dest or ROOT/'target_sizes.png',dpi=78 if dest else 146,facecolor='white');plt.close(fig)
if __name__=='__main__':draw(*sys.argv[1:])
