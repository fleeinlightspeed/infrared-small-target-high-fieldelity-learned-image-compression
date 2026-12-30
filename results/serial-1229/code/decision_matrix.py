"""Rebuild paired overall and small-object differences for the fixed deployment examples."""
from report import ROOT,load,aligned,read,compare,ratio,save_csv
def records():
    L,base=load('E01','test')
    def small(r):return [dict(a,sse=sum(t['sse'] for t in a['objects'] if t['area']<=16)) for a in r]
    def gain(a,b):return float(ratio(sum(x['sse'] for x in a),sum(y['sse'] for y in b)))
    def ids(r):return [[(q['id'],q['area']) for q in a['objects']] for a in r]
    assert sum(1 for a in L for t in a['objects'] if t['area']<=16)==368
    assert sum(len(a['objects']) for a in L)==945 and ids(base)==ids(L)
    cases=[('E01','E00','原版 4×8'),('CG01','G01','更换 Gain'),('CG04','G04','解冻 Split'),('CD06','D06','对数奖励末轮'),
           ('CI04','I04','缩短为 4×6'),('CI06','I06','2×16，无 Delta'),('C03','E03','4×8，无 Delta'),
           ('C02','E02','改用贪心打分'),('C04','E04','贪心，无 Delta')]
    data=[]
    for k,method,why in cases:
        if k!='E01':assert read(ROOT/'assets'/(k+'-frozen.json'))['source']==method
        l,z=load(k,'test')
        aligned(l,L,True);assert ids(l)==ids(z)
        a=compare(base,z);b=compare(small(base),small(z))
        summary=read(ROOT/'runs'/k/'test/verified.json')
        assert abs(summary['metrics']['gain']-gain(L,z))<1e-10
        if k!='E01':
            for key in ['delta','lo','hi']:assert abs(a[key]-summary['contrasts']['E01'][key])<=1e-12
        data.append(dict(arm=k,method=method,setting=why,overall=gain(L,z),small=gain(small(L),small(z)),
                    diff=a['delta'],lo=a['lo'],hi=a['hi'],small_diff=b['delta'],small_lo=b['lo'],small_hi=b['hi']))
    save_csv(ROOT/'decision_matrix.csv',data)
    return data
def draw(data):
    from draw_core import normal,bold,ink,muted,teal,coral,plt
    fig=plt.figure(figsize=(13.5,7.6),facecolor='white')
    def write(x,y,t,c=ink,s=12,w=False,h='left'):
        fig.text(x,y,t,fontproperties=bold if w else normal,fontsize=s,color=c,ha=h,va='center')
    write(.041,.943,'总体增益与小目标增益要分开看',ink,22,True)
    write(.041,.886,'664 张历史图  ·  固定权重  ·  编码端零次重建  ·  每张交付文件不超过原始 L',muted,12)
    top=.748; pitch=.066
    cmap=[ink,teal,teal,teal,'#305DA1','#305DA1','#305DA1',coral,coral]
    write(.041,.812,'条件',muted,11,True)
    write(.313,.812,'全部目标',ink,12,True,'right')
    write(.412,.812,'小目标',ink,12,True,'right')
    for i,row in enumerate(data):
        y=top-i*pitch
        write(.04,y,row['method'],cmap[i],12,True)
        write(.102,y,row['setting'],ink,12)
        for x,col in [(.313,'overall'),(.412,'small')]:
            val=row[col]
            win=val==max(r[col] for r in data)
            write(x,y,f'{val:+.3f}',teal if win else ink,12,win,'right')
    def axis(left,title,tag,span,step):
        width=.226
        write(left,.812,title,ink,12,True)
        ax=fig.add_axes([left,top-8.5*pitch,width,9*pitch])
        for edge in ax.spines.values():edge.set_visible(False)
        ax.set_yticks([]);ax.set_xlim(*span);ax.set_ylim(-.5,8.5)
        ax.set_xticks(step)
        ax.tick_params(axis='x',labelsize=10,colors=muted,length=0,pad=5)
        ax.axvline(0,color='#8499a6',lw=1.15,zorder=1)
        for z in step:
            if z!=0:ax.axvline(z,color='#e4ebef',lw=.85,zorder=0)
        for i,row in enumerate(data):
            y=8-i;v=row[tag+'diff'];a,b=row[tag+'lo'],row[tag+'hi']
            assert span[0]<a<=v<=b<span[1],(a,v,b)
            ax.plot([a,b],[y,y],lw=2,color=cmap[i],alpha=.81,zorder=2)
            ax.scatter(v,y,s=56,facecolor=cmap[i],edgecolor='white',lw=.9,zorder=3)
    axis(.466,'全部目标相对原版的差值','',(-.25,.31),[-.2,-.1,0,.1,.2,.3])
    axis(.734,'小目标相对原版的差值','small_',(-.55,.45),[-.4,-.2,0,.2,.4])
    for k in [.5,3.5,6.5,8.5]:
        y=top-k*pitch
        fig.add_artist(plt.Line2D([.04,.961],[y,y],transform=fig.transFigure,lw=.8,color='#e1e9ed'))
    write(.041,.10,'表格为相对 L 的合并目标 PSNR 增益（dB）。右图的零线代表原版 E00。点为差值，线为逐图配对的单项 95% 区间。',muted,11)
    write(.041,.054,'小目标面积不超过 16 像素，共 368 / 945 个。分组用于解释结果。两幅图的刻度不同，区间未做 38 项同时校正。',muted,11)
    fig.savefig(ROOT/'decisions.png',dpi=145,facecolor='white')
if __name__=='__main__':
    import sys
    data=records()
    if '--no-figure' not in sys.argv:draw(data)

