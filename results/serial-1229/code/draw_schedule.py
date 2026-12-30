"""Display held timing and paired historical-test quality without treating the two splits as interchangeable."""
import csv,sys
from draw_core import *
from confirm_effects import testid
from matplotlib.patches import Rectangle

def draw(split='test',dest=None):
    assert split=='test' or dest
    rows={r['arm']:r for r in csv.DictReader((ROOT/'timing_schedule.csv').open(encoding='utf-8-sig'))}
    group=['I01','I02','I03','I06','I04','E00','E03']
    names=['1 × 24','1 × 32','2 × 16','2 × 16','4 × 6','4 × 8','4 × 8']
    ref='E01' if split=='test' else 'E00'
    stat=[]
    for arm,tag in zip(group,names):
        k=testid(arm) if split=='test' else arm
        rec=read(ROOT/'runs'/k/split/'verified.json')
        m=rec['metrics'];vs=rec['contrasts'].get(ref,dict(lo=0.,hi=0.,delta=0.))
        if k!=ref:assert ref in rec['contrasts']
        assert m['max_synth']==0 and m['oversize']==0
        stat.append(dict(k=k,blocks=tag,ms=float(rows[arm]['mean']),gain=m['gain'],edits=m['edits'],bad=m['worse'],
                         delta='无' if arm in ['E03','I06'] else '有',lo=vs['lo'],hi=vs['hi'],effect=vs['delta']))
    fig=plt.figure(figsize=(13.8,7.7),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    def tx(x,y,s,size=11,c=ink,b=False,align='left'):label(ax,x,y,s,size,c,b,va='center',ha=align)
    def rect(x,y,w,h,c):ax.add_patch(Rectangle((x,y-h/2),w,h,facecolor=c,edgecolor='none'))
    tx(.042,.924,'把四块改为两块，能换来多少时间？',22,ink,True)
    tx(.042,.853,'同一动作网络与初始 Gain   /   延迟取 64 张开发图交错计时   /   质量、提交动作及变差图数取'+(' 664 张历史测试' if split=='test' else ' 64 张开发图预览'),11.4,muted)
    for x,v,ha in [(.042,'配置','left'),(.132,'分块','center'),(.211,'Delta','center'),(.268,'编码 ms','left'),(.499,'目标 dB','right'),(.655,'相对原版的目标增益差 dB','center'),(.85,'动作数','right'),(.958,'变差图数','right')]:
        tx(x,.758,v,10.8,muted,True,ha)
    left=.531;right=.779
    lo=min(-.25,np.floor(min(x['lo'] for x in stat)*5)/5)
    hi=max(.15,np.ceil(max(x['hi'] for x in stat)*5)/5)
    def loc(v):return left+(right-left)*(v-lo)/(hi-lo)
    for i,row in enumerate(stat):
        y=.683-.068*i
        if row['k']==ref:rect(.036,y,.928,.063,'#eaf2f5')
        color=teal if row['blocks']=='2 × 16' else ink
        tx(.042,y,row['k'],11,color,True)
        tx(.132,y,row['blocks'],11.8,color,True,'center')
        tx(.211,y,row['delta'],11,muted,False,'center')
        rect(.267,y,.097,.023,'#ebf0f5');rect(.267,y,.097*row['ms']/235,.023,teal if color==teal else '#778fa3')
        for name,x,fmt in [('ms',.412,'.1f'),('gain',.499,'+.3f'),('edits',.85,'.1f'),('bad',.958,'d')]:
            tx(x,y,format(row[name],fmt),11.2,color,name=='gain','right')
        ax.plot([loc(row['lo']),loc(row['hi'])],[y,y],lw=2.1,c=color,solid_capstyle='round',zorder=4)
        ax.scatter(loc(row['effect']),y,s=58,color=color,edgecolor='white',linewidth=.8,zorder=5)
    ax.plot([.04,.96],[.721,.721],color='#cedce4',lw=1.)
    for v,s,col in [(lo,f'{lo:.1f}',muted),(-.1,'−0.10',coral),(0.,'0',muted),(hi,f'{hi:.1f}',muted)]:
        u=loc(v)
        if v in [-.1,0.]:ax.plot([u,u],[.243,.72],zorder=2,ls='--' if v else '-',lw=1,color=col,alpha=.75)
        tx(u,.218,s,9.2,col,False,'center')
    tx(.042,.132,'每行代表一个固定配置。横线是对同图原版的配对 95% 区间，红虚线是暂设的 −0.10 dB 界线。变差按原始 L 判断。',11,muted)
    tx(.042,.074,'编码从原图和预测掩码开始，包括生成 L 与最后试码。所有条件均为零次合成，交付逐图不超长。图中时间与质量来自不同划分。' if split=='test' else '仅供版式核对。',11,muted)
    fig.savefig(dest or ROOT/'schedule_test.png',dpi=77 if dest else 148,facecolor='white')
    plt.close(fig)
if __name__=='__main__':draw(*sys.argv[1:])
