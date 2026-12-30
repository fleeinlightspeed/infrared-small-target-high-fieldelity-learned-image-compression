"""Archived 38 complete epochs and the fixed-trajectory credit audit."""
from draw_core import *
import csv,sys
p=ROOT/'block_archive'
def rows(f):return list(csv.DictReader((p/f).open(encoding='utf-8-sig')))
def chart(dest=None):
    fig=plt.figure(figsize=(14.6,8.1),facecolor='white')
    def text(x,y,s,size=11,color=ink,strong=False,**kw):
        return fig.text(x,y,s,fontproperties=bold if strong else normal,fontsize=size,color=color,**kw)
    text(.05,.927,'奖励更贴近最终文件，能否改善训练结果？',22,ink,True)
    text(.05,.864,'各组均从同一零重建 R4 开始。历史日志包含 22,154 组，每组从同一父状态采 8 条后缀。开发集按真实交付的文件评分。',12,muted)
    a=fig.add_axes([.082,.256,.446,.446])
    b=fig.add_axes([.716,.256,.226,.446])
    text(.05,.778,'64 张开发图的目标 PSNR 增益（dB）',14,ink,True)
    text(.586,.778,'优势与最终相对收益方向相反的比例',14,ink,True)
    axes(a);axes(b)
    a.set_xlim(-.15,10.25);a.set_xticks(range(0,11))
    a.set_ylim(1.485,1.75)
    a.set_yticks([1.5,1.55,1.60,1.65,1.70])
    a.axhline(gain('E00'),c=ink,ls='--',lw=1.2,alpha=.76)
    label(a,10.1,gain('E00')+.006,'第 0 轮  +1.718',10,ink,True,ha='right')
    b.set_yticks([]);b.set_xlim(0,.4);b.set_xticks([0,.1,.2,.3],['0','10%','20%','30%'])
    b.set_ylim(-.53,3.6);b.grid(axis='x',color='#DDE6ED')
    names=['A1  仅当前块','A2  先标准化','A3  先折扣','A4  无折扣']
    palette=['#46739F','#9762B3',coral,teal]
    for i,r in enumerate(rows('same_formulas.csv')):
        k=r['formula'];series=rows(k+'/epochs.csv');g=[gain('E00')]+[float(t['gain']) for t in series]
        c=palette[i]
        a.plot(range(len(g)),g,marker=['o','D','s','^'][i],c=c,ms=6.2,lw=1.95,markeredgewidth=.5,markeredgecolor='white')
        rate=float(r['opposite_rate']);y=3-i
        label(b,-.548,y,names[i],11,c,True,va='center',transform=b.get_yaxis_transform())
        b.barh(y,rate,.39,color=c)
        label(b,rate+.012,y,f'{rate:.1%}',11,ink,True,va='center')
    a.set_xlabel('训练轮次',fontproperties=normal,color=muted)
    text(.05,.12,'左图的 A3 只有 8 个完整轮次。右图把四种公式用于同一批已记录的 18,656 组后缀，仅比较优势和组内最终收益偏差都非零的情形。',10.6,muted)
    text(.05,.066,'A4 的 0% 由无折扣求和与终点修正保证。它仅说明两种打分方向一致，不能保证后续图像会改善。',11,ink,True)
    fig.savefig(dest or ROOT/'credit.png',dpi=79 if dest else 145,facecolor='white')
    plt.close(fig)
if __name__=='__main__':chart(*sys.argv[1:])

