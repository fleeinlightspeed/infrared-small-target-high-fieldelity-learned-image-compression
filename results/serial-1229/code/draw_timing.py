"""Paired timing and stage measurements. The two runs have separate denominators."""
from draw_core import *
from matplotlib.patches import Rectangle
import csv,sys
def get(q):return list(csv.DictReader((ROOT/('timing_'+q+'.csv')).open(encoding='utf-8-sig')))
def draw(dest=None):
    items=get('stages')
    m={r['stage']:float(r['mean']) for r in items}
    ms=sum(m.values());L=sum(v for key,v in m.items() if key.startswith('L_'))
    full=get('full')
    block={r['scorer']:float(r['total_ms']) for r in get('summary')}
    d=block['learned']-block['rule']
    fig=plt.figure(figsize=(13.5,7.45),facecolor='white')
    a=fig.add_axes([0,0,1,1]);a.set_axis_off();a.set_xlim(0,1);a.set_ylim(0,1)
    def txt(x,y,s,size=11,c=ink,b=False,align='left'):label(a,x,y,s,size,c,b,va='center',ha=align)
    def rect(x,y,w,h,c):a.add_patch(Rectangle((x,y-h/2),w,h,facecolor=c,edgecolor='none'))
    txt(.047,.918,'零重建编码的时间花在哪里？',22,ink,True)
    txt(.047,.852,'RTX 4090   /   64 张同图复测   /   256 × 256   /   预热后逐图执行   /   从原图和已有预测掩码到交付码流，单位 ms',11.7,muted)
    a.plot([.047,.953],[.803,.803],c='#d6e1e9',lw=1.3)
    a.plot([.544,.544],[.237,.746],c='#d6e1e9',lw=1)
    txt(.047,.746,f'原版 R4 分段计时   ·   合计 {ms:.1f} ms',14,ink,True)
    rows=[('原始 L 编码',L,muted),('块后熵模型上下文',m['edit_context'],teal),('候选和响应',m['edit_proposal'],teal),
          ('最终试码',m['edit_packet'],teal),('其他操作',m['edit_other'],grey),('Delta',m['edit_delta'],grey),
          ('动作策略',m['edit_one_block'],coral),('初始 Gain',m['edit_gain'],grey)]
    assert abs(sum(y for x,y,c in rows)-ms)<1e-8
    for i,(name,y,c) in enumerate(rows):
        pos=.68-i*.0585
        txt(.047,pos,name,11.6,coral if c==coral else ink,c==coral)
        rect(.208,pos,.195,.023,'#edf3f7');rect(.208,pos,.195*y/L,.023,c)
        txt(.459,pos,f'{y:.1f}',11.4,c if c in (teal,coral) else ink,True,'right')
        txt(.518,pos,f'{100*y/ms:.1f}%',10.4,muted,False,'right')
    txt(.574,.746,'同图交错计时   ·   完整编码',14,ink,True)
    for i,(r,name) in enumerate(zip(full,['动作网络 + Delta','规则 + Delta','动作网络','规则'])):
        pos=.674-i*.062
        txt(.574,pos,name,11.1)
        txt(.84,pos,f"{float(r['mean']):.1f} ms",11.7,ink,True,'right')
        diff=float(full[0]['mean'])-float(r['mean'])
        txt(.95,pos,'参照' if i==0 else f'省 {diff:.1f} ms',11.1,muted if i==0 else teal,False,'right')
    a.plot([.574,.953],[.437,.437],c='#d6e1e9',lw=1)
    txt(.574,.383,'只替换同一候选块的打分方式',13.5,ink,True)
    txt(.574,.318,f"每图从 {block['learned']:.2f} 降至 {block['rule']:.2f} ms，省 {d:.2f} ms",14,coral,True)
    txt(.574,.256,'244 个相同块，含 CUDA 图重放和块内状态更新。',10.9,muted)
    a.plot([.047,.953],[.199,.199],c='#d6e1e9',lw=1.2)
    txt(.047,.137,'两批计时各自使用同一进程。左侧逐段同步，右侧轮换四种方法的执行顺序。不同批次的绝对时长受机器负载影响。',11,muted)
    txt(.047,.080,'整图换成规则会改变轨迹、停点与试码。只计打分的净差约占整图 0.7%。两次重放的输出均逐字节对齐原实验。',11,muted)
    fig.savefig(dest or ROOT/'timing.png',dpi=79 if dest else 152,facecolor='white');plt.close(fig)
if __name__=='__main__':draw(*sys.argv[1:])
