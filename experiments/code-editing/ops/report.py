"""Build the Chinese report from stored packet measurements."""
import json,argparse,math,csv
from pathlib import Path
from collections import Counter
import layout as l
from labels import short
from layout import table,cards,page

def read(p):return json.loads(p.read_text())
def rows(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def number(x,d=3):return '—' if x is None else f'{x:.{d}f}'
def delta(x,d=3):return '—' if x is None else f'{x:+.{d}f}'.replace('-','−')
def percent(p,d=2):return delta(p,d)+'%'
def span(a,b,d=2,sign=False):
    if a is None or b is None:return '—'
    fmt=delta if sign else number
    return f'[{fmt(a,d)}, {fmt(b,d)}]'.replace('-','−')
def ci(r,metric='target',d=2):return span(r[metric+'_lo'],r[metric+'_hi'],d)
def note(s):return '<p class="note">'+s+'</p>'
def callout(s):return '<div class="box">'+s+'</div>'
def lead(s):return '<p class="lead">'+s+'</p>'
def head(s):return '<h2>'+s+'</h2>'
def para(s):return '<p>'+s+'</p>'
def index(seq,k='label'):return {a[k]:a for a in seq}
def nice(k):return short(k).replace(' · 限长','').replace(' · 2k','')
def ctrl(k):return nice(k)+('（限长）'if k.endswith('_cap')else '')
def link(url,title):return f'<a href="{url}">{title}</a>'
class Data:
    def __init__(self,p):
        self.p=p
        self.info=read(p/'stats.json')
        self.audit=read(p/'audit.json')
        self.n=self.audit['n']
        self.rows={a['label']:{**a,**b}for a,b in zip(self.info['rows'],self.audit['rows']) if a['label']==b['label']}
        assert len(self.rows)==len(self.info['rows'])
        self.origin=self.info['rows'][0]['label']
        self.base=self.rows[self.origin]
        self.pairs={(a['before'],a['after']):a for a in self.info['pairs']}
        dt=read(p/'details.json')
        self.gates=index(dt['gates'],'tag')
        self.sub={(a['label'],a['subset']):a for a in dt['subgroups']}
        for attr,filename in [('vsA','versus_A'),('det','detector'),('changes','index_changes')]:
            if (p/(filename+'.json')).exists():setattr(self,attr,index(read(p/(filename+'.json'))))
    def __getitem__(self,k):return self.rows[k]
    def compare(self,pre,post):return self.pairs[pre,post]
G='L100_gao';F='L100_naive';H='L100_li02';V='L100_li';Z='Zlocal_raw'
methods=[G,F,H,V]
def a_summary(base,joint,plain):
    rows=base.vsA
    a=rows['A'];l0=rows['L']
    html=lead(f'主指标是全部目标像素汇总的 PSNR，原版 A 是效果基准。NUDT-SIRST {base.n} 张，{a["objects"]} 个目标。目标质量增益、背景变化和文件大小均相对同一批 A 的实际文件。')
    singles={'Aone_Sharp_raw':'A + 核心锐化','Aone_Feed_raw':'A + 残差反馈','Aone_Unit_raw':'A + 单整数修正'}
    allrows=[('原版 A',a),('L 单次编码',l0)]
    if plain and plain.n==base.n:
        assert plain.info['names']==base.info['names'] and plain.base['bytes']==a['bytes']
        allrows.extend((v,plain[k])for k,v in singles.items())
    allrows.extend([('L + Gao 末步',rows[G+'_raw']),('L + Gao 选优',rows[G+'_cap']),('L + Li 末步',rows[H+'_raw']),('L + Li 选优',rows[H+'_cap']),('L + 单点 16 轮',rows[Z])])
    if joint and joint.n==base.n:
        allrows.append(('L + 双点 32 轮',joint.vsA['TPair32_raw']))
    html+=table(['方案','实际 bpp','字节变化','目标 dB','增益','95% 区间','背景变化'],
        [[k,number(z['bpp'],6),percent(z['rate_pct']),number(z['target']),delta(z['target_gain']),ci(z, d=2),delta(z['bg_gain'])]for k,z in allrows],'tight',[0,1])
    html+=note('各质量列单位均为 dB。Gao、Li 在 L 上各更新 100 步。Li 用 1∶0.2。选优方案在 7 个真实文件与原 L 之间选择，只要求所选文件不超过 L 的长度。L 系列可能在个别图上超过 A。')
    html+=head('编码时额外付出了什么')
    markers=[['原版 A','无提示','1 / 0','1','A 原解码器'],['L','检测与四尺度调制','1 / 0','1','L 权重，语法不变']]
    if plain:
        markers.extend([['核心锐化','检测与局部均值','1 / 0','1','A 原解码器'],['残差反馈','检测与一次合成','2 / 0','1','A 原解码器'],['单整数修正','检测与一次合成','1 / 1','1','A 原解码器']])
    markers.extend([['Gao 或 Li 选优','逐图更新潜变量','1 / 100','8','可变步长多 5 字节'],['整数搜索','每轮 24 个候选','1 / ≤32','≤13','与主干一致']])
    html+=table(['路线','主要操作','分析 / 反传','编码数','解码依赖'],markers,'tight')
    html+=note('按最小实现路径列出分析变换与反向传播的调用数，编码数包含参考文件。另行验证、检测和离线评测未计入。论文方法末步可以只编码一次，Li 还要算特征和纹理损失。各行码率有差异，一处工作点不能代替完整曲线。')
    return page('以原版 A 衡量目标质量与编码代价','主要结论　/　同图对照',html)

def direct_page(d,l32):
    alt=read(d.p/'original_a.json');stops=index(alt['stops'])
    assert d.info['names']==l32.info['names']
    assert d.base['bytes']==l32.vsA['A']['bytes']
    captions={'gao':'Gao 可变步长','naive':'Gao 固定步长','li02':'Li 1∶0.2'}
    tests=[(k,v)for k,v in captions.items()if 'A100_'+k in alt['methods']]
    html=lead(f'去掉 L 的四尺度调制，直接用原版 A 的权重与分析变换。共 {d.n} 张。每个对照重新生成的起始文件均与原版 A 逐字节一致。预测区域只影响优化和文件选择。')
    html+=head('每张图 100 步　·　全部增益相对原版 A')
    table_rows=[]
    for k,label in tests:
        for parent in ['A','L']:
            for suffix,caption in [('_raw','末步'),('_cap','选优')]:
                key=parent+'100_'+k+suffix
                row=(d.rows if parent=='A'else l32.vsA)[key]
                table_rows.append([parent+' + '+label+' '+caption,number(row['target']),delta(row['target_gain']),ci(row),
                      percent(row['rate_pct']),delta(row['bg_gain']),row['longer']])
    html+=table(['方法','目标 dB','增益','95% 区间','字节变化','背景变化','更长图'],table_rows,'tight')
    html+=note('每个主干先独立优化。选优只保留不超过本主干原始字节数且全图 SSE 增加不超过 1% 的候选，再与起点比较预测加权误差。更长图指完整文件比 A 更长的图片数量。')
    html+=head('在 A 上只保留一个停止点会怎样')
    html+=table(['单次尝试','1 步','5 步','10 步','25 步','50 步','75 步','100 步'],[
        [label]+[delta(stops['A100_'+k+'@'+str(t)+'_single']['target_gain'])for t in [1,5,10,25,50,75,100]]for k,label in tests],'tight')
    html+=note('上表单位为 dB。每项仅允许该停止点和 A 回退，共两个文件。停止点沿用 100 步的温度日程，未按 GT 选择新的默认步数。逐步直接输出及其实际 bpp 见 single_trial.csv。')
    if ('gao',captions['gao'])in tests:
        s=d.info['notes']['A100_gao']['selected_steps'];parts='，'.join(f"第 {k} 步 {v} 张"for k,v in s.items()if k!='0')
        html+=callout(f"Gao 可变步长的 7 次选优在 {s.get('0',0)} 张上沿用原始 A。实际选中的候选分布为{parts or '空'}。以上结果按探索性小样本解读。")
    return page('把论文方法直接用在原版 A 上','排除 L 的影响　/　32 张',html)

def one_pass(d):
    cases=[('Sharp','核心锐化'),('Feed','残差反馈'),('Unit','单整数修正')]
    html=lead(f'只用一次确定的修正。共 {d.n} 张，以 A 为起点，保持 A 的权重、熵编码、步长和解码器。编码端的 M 取 MSHNet 预测概率大于 0.5 的像素。')
    html+=head('直接发送唯一生成的文件')
    html+=table(['方案','实际 bpp','字节变化','目标 dB','增益','95% 区间','逐目标','背景'],[
        [k,number(r['bpp'],6),percent(r['rate_pct']),number(r['target']),delta(r['target_gain']),ci(r),number(r['instance']),number(r['bg'])]
        for k,r in [('原版 A',d.base)]+[(name,d['Aone_'+key+'_raw'])for key,name in cases]],'tight',[0])
    html+=head('三条路线都无需新训练')
    html+=para('<b>核心锐化</b>　在核心上加回原像素和周围 3 × 3 均值之差的四分之一，再送入 A。这是唯一保持一次分析变换且无需合成和反传的输入修正。')
    html+=para('<b>残差反馈</b>　先在编码端用取整后的潜变量重建一次，把预测核心上丢失的残差加回原图，再按原版 A 编码。只有第二次分析需要写出文件。')
    html+=para('<b>单整数修正</b>　求预测区域亮度平方误差对主整数的梯度。在已激活的通道内找绝对梯度最大的位置，沿负梯度改动一个整数。保留原超先验。')
    html+=head('单次输出的风险与备用方案')
    html+=table(['方案','改善图','退化图','更长图','回退后增益','字节变化','沿用 A'],[
        [name,r['improved'],r['worse'],r['longer'],delta(t['target_gain']),percent(t['rate_pct']),t['base_stream']]
        for key,name in cases for r,t in [(d['Aone_'+key+'_raw'],d['Aone_'+key+'_cap'])]],'tight')
    html+=note('前三列使用直接输出。后三列允许在修正文件和原 A 文件之间选优，额外编码原 A 一次。若超过 A 的字节数或全图误差上限，回退到 A。通过两个上限后按编码端预测加权误差选择。两条路径不传掩码。')
    return page('一次修正能保住多少目标细节？','无需迭代　/　原版解码',html)

def decision(main,joint,root):
    code='TPair32_raw'
    assert main.n==joint.n and main.info['names']==joint.info['names']
    assert main[Z]['bytes']==joint[Z]['bytes'] and main['L']['target']==joint['L']['target']
    r=joint[code];a=joint.vsA[code]
    z={q['scope']:q for q in read(joint.p/'versus_Z.json')if q['method']=='TPair32'}
    fx={(q['comparison'],q['scope']):q for q in read(joint.p/'factorial.json')if q['metric']=='target_sse'}
    same=fx['pair_32','all'];more=fx['more_z','all']
    best=max([k+'_cap'for k in methods],key=lambda key:main[key]['target'])
    kind='全量'if main.n==664 else '首批'
    html=lead(f"NUDT-SIRST {kind} {main.n} 张，共 {r['objects']} 个真值目标。固定 L 的第 100 轮权重，编码时仅用原图和 MSHNet 预测。解码器保持不变。以每张 L 的文件长度为上限，实测双点 32 轮有 {r['longer']} 张超长。")
    html+=cards([('双点 32 轮 · 目标 PSNR',number(r['target'])+' dB',f"相对 A {delta(a['target_gain'])} dB"),
        ('相对 Z 16 轮',delta(z['all']['gain'])+' dB','95% 区间 '+span(z['all']['lo'],z['all']['hi'])),
        ('实际 bpp',number(r['bpp'],6),f"总字节相对 L {percent(r['rate_pct'])}")])
    html+=head('同一批输入，完整编码、解码后计分')
    labels={'A':'原版 A','L':'带预测框的 L',Z:'Z 单点 16 轮','TPair16_raw':'双点 16 轮','TLongZ_raw':'单点 32 轮',code:'双点 32 轮'}
    fields=['target','instance','small_psnr','miss_psnr','bg']
    html+=table(['方法','实际 bpp','目标像素','逐目标','≤16 像素','漏检','背景'],
        [[text,number(v['bpp'],6),*[number(v[k])for k in fields]]for t,text in labels.items()for v in [joint.vsA[t]]],'tight',[5])
    html+=note(f"目标像素列以全部 {r['target_px']:,} 个像素汇总，逐目标列先将各目标均方误差等权平均。后两组分别有 {r['small_n']} 个小目标和 {r['miss_n']} 个与预测核心无交集的目标，也按目标等权。各质量列单位均为 dB。")
    html+=head('把多跑的轮数和双点候选分开')
    html+=para(f"将原 Z 从 16 轮延长为 32 轮，目标 PSNR 改变 {delta(more['change'])} dB。保持 32 轮、每轮 24 个候选，再将其中六个单点改成双点，额外改变 {delta(same['change'])} dB，95% 区间 {span(same['lo'],same['hi'])}。")
    if 'remaining'in z:
        q=z['remaining']
        html+=para(f"最初 32 张用于探索。余下 {q['n']} 张独立核对时，双点 32 轮相对 Z 16 轮改变 {delta(q['gain'])} dB，区间 {span(q['lo'],q['hi'])}。其中 {q['win']} 张目标误差下降，{q['loss']} 张上升。")
    html+=callout(f"论文编码端的四种 100 步配置中，逐图限长后以 {nice(best)} 的目标 PSNR 最高，较 L 变化 {delta(main[best]['target_gain'])} dB。双点 32 轮相对 L 改变 {delta(r['target_gain'])} dB，背景变化 {delta(r['bg_gain'],4)} dB。")
    html+=note('同一工作点的实际文件比较。A 是效果基准，逐图限长仍依据 L。更高的目标 PSNR 不保证检测改善。完整训练、全码率曲线和不同训练种子的比较均不在本次实验内。')
    return page('联合修改两个潜变量的实测收益','研究摘要　/　'+kind+'对照',html)

def overview(s):
    r=s[Z];a=s.vsA[Z];l0=s['L']
    caps=[t+'_cap'for t in methods]
    best=max(caps,key=lambda t:s[t]['target']);c=s[best]
    diff=s.compare(best,Z)
    html=lead(f'在 NUDT-SIRST 的 {s.n} 张测试图上，用同一份 FTIC 第 100 轮 L 权重比较清华 Gao 等的码编辑、哈工大 Li 等的潜变量细化和项目 Z。复现范围是编码端优化，原论文的完整训练流程与网络权重没有复现。')
    html+=cards([('Z 相对 L 的目标 PSNR',delta(r['target_gain'])+' dB','按全部目标像素汇总'),
                 ('Z 相对 L 的完整字节数',percent(r['rate_pct']),f'{r["longer"]} 张超过 L 的文件长度'),
                 ('Z 相对原版 A',delta(a['target_gain'])+' dB',f'实际字节数变化 {percent(a["rate_pct"])}')])
    html+=head('逐图不超过 L 的文件大小')
    lines=[]
    for k in ['L',*caps,Z]:
        v=s[k]
        lines.append([nice(k),number(v['bpp'],6),number(v['target']),delta(v['target_gain'])if k!='L'else '—',
                     ci(v)if k!='L' else '—',number(v['instance']),number(v['bg']),str(v['base_stream'])if k!='L'else '—'])
    html+=table(['方法','实际 bpp','目标','增益','95% 区间','逐目标','背景','沿用 L'],lines,'tight',[len(lines)-1])
    html+=note('PSNR 单位为 dB。目标列先汇总像素误差，逐目标列等权平均每个连通域的 MSE 后换算。区间是相对 L 的目标增益，按图配对重采样 5,000 次。')
    html+=callout(f'加入项目限长规则后，论文迁移组中目标 PSNR 最高的是 <b>{nice(best)}</b>，相对 L 为 {delta(c["target_gain"])} dB。Z 相对该组为 <b>{delta(diff["gain_db"])} dB</b>，配对区间 {span(diff["lo"],diff["hi"])}。')
    html+=head('从原版 A 到 L，再到 Z')
    html+=table(['流程','总字节','实际 bpp','目标 dB','相对 A','背景 dB','DISTS ↓'],[
             [title,f'{q["bytes"]:,}',number(q['bpp'],6),number(q['target']),delta(q['target_gain'])if k!='A'else '—',
              number(q['bg']),number(q['dists'],5)] for k,title in [('A','A 原版'),('L','L 编码器调制'),(Z,'L 加 Z 整数搜索')]for q in [s.vsA[k]]],'',[2])
    html+=para(f'Z 在 {r["improved"]} 张图上降低了目标平方误差，{r["worse"]} 张上升。相对 L，背景 PSNR 变化为 {delta(r["bg_gain"])} dB。评价基准为 A，逐图预算为 L。')
    html+=note(f'共 {l0["objects"]:,} 个八连通真值目标，{l0["target_px"]:,} 个目标像素，占全部像素 {l0["target_px"]*100/(s.n*65536):.4f}%。编码和选包只用原始输入与 MSHNet 预测。测试集在项目中已多次使用，结论按探索性比较解读。')
    return page('在同一张图的字节预算内，谁保住了目标','主结果　/　RTX 4090',html)

def plot(s):
    # Both raw and byte-feasible positions for each project transfer, on the same axes.
    keys=[(t,t+'_raw',t+'_cap')for t in methods]+[('Z',Z,Z)]
    picks=[s[k]for t,a,b in keys for k in (a,b)]
    vals=[v['rate_pct']for v in picks]+[0.]
    lower=math.floor(min(vals))-1;upper=math.ceil(max(vals))+1
    lo=math.floor(min(v['target_gain']for v in picks))-.5;hi=math.ceil(max(v['target_gain']for v in picks))+.5
    X=lambda x:70+(x-lower)*575/(upper-lower)
    Y=lambda y:22+(hi-y)*191/(hi-lo)
    svg='<svg viewBox="-33 0 746 265"><rect x="-33" width="746" height="265" rx="6" fill="#f4f8f9"/>'
    def line(x0,y0,x1,y1,col='#d7e2e7',w=1):
        return f'<path d="M{x0} {y0}L{x1} {y1}" stroke="{col}" stroke-width="{w}"/>'
    def label(x,y,txt,color='#466575',anchor='middle',size=11):
        return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{txt}</text>'
    for j in range(math.ceil(lo),math.floor(hi)+1,max(1,math.ceil((hi-lo)/7))):
        svg+=line(70,Y(j),645,Y(j))+label(60,Y(j)+4,f'{j}','#466575','end')
    tick=max(1,math.ceil((upper-lower)/8))
    for j in range(math.ceil(lower/tick)*tick,upper+1,tick):
        svg+=line(X(j),20,X(j),216)+label(X(j),232,str(j)+'%')
    svg+=line(X(0),20,X(0),215,'#8099a6')+line(70,Y(0),645,Y(0),'#8099a6')
    svg+=label(14,16,'Δ dB','#466575','start')+label(341,253,'完整字节数相对 L 的变化')
    for idx,(t,a,b)in enumerate(keys):
        col=['#2a6093','#965428','#81457f','#466652','#008479'][idx]
        A=s[a];B=s[b]
        x,y=X(A['rate_pct']),Y(A['target_gain']);xx,yy=X(B['rate_pct']),Y(B['target_gain'])
        if t!='Z':
            svg+=line(x,y,xx,yy,col,1.4)+f'<circle cx="{x}" cy="{y}" r="5.3" stroke="{col}" stroke-width="2" fill="white"/>'
            dx=[3,-9,9,9][idx];dy=[-24,-15,24,10][idx]
            if t in (H,V):dy=21 if t==H else 39
            text=['Gao 调整 Δy','Gao 固定步长','Li 1∶0.2','Li 25∶1'][idx]
            svg+=label(x+dx,y+dy,text,col,'end' if dx<0 else 'start',12)
        else:svg+=label(x-14,y+4,'Z '+delta(A['target_gain'])+' dB',col,'end',13)
        svg+=f'<circle cx="{xx}" cy="{yy}" r="{5 if t=="Z" else 3.8}" fill="{col}" />'
    return svg+'</svg>'

def tradeoffs(s):
    html=lead('主实验记录四种优化在第 100 步的直接输出。Gao 调整主量化步长 Δy，另测固定步长的版本。Li 使用论文图 4 的前景与背景 1∶0.2，并增加与 Gao 相同的 25∶1 比例。')
    html+=plot(s)
    html+=note('空心点为第 100 步的直接输出，实心点为限长后的输出。线段只连接两种规则的结果。Z 一直按原方案验收，只有一个点。横轴越靠左文件越小，纵轴越高目标失真越低。')
    html+=head('直接输出的实际代价')
    lines=[]
    for key in ['L',*[t+'_raw'for t in methods],Z]:
        a=s[key]
        lines.append([nice(key),number(a['bpp'],6),percent(a['rate_pct']),number(a['target']),delta(a['target_gain']),
                      delta(a['bg_gain']),number(a['dists'],5),str(a['longer'])])
    html+=table(['方法','实际 bpp','字节变化','目标','Δ 目标','Δ 背景','DISTS ↓','超限图'],lines,'tight',[5])
    html+=head('候选在哪一步被筛掉')
    html+=table(['方法','检查点数','通过字节','通过全图误差','两者同时','预测分数更好','实际换帧'],[
        [nice(t+'_raw'),7,g['size'],g['full'],g['both'],g['all_three'],s[t+'_cap']['n']-s[t+'_cap']['base_stream']]for t in methods for g in [s.gates[t]]],'tight')
    html+=note('各列按图计数。每图在第 1、5、10、25、50、75、100 步试编码。通过两项要求同一个候选字节不增、全图亮度 SSE 至多增加 1%。随后按预测权重选误差最小的文件，可沿用 L。')
    raw=s[H+'_raw'];z=s[Z]
    html+=callout(f'Li 1∶0.2 的整图 DISTS 变化为 {delta(raw["dists_delta"],5)}，目标 PSNR 变化为 {delta(raw["target_gain"])} dB。DISTS 越低表示整体感知差异越小。评估目标灰度重建仍要看局部误差。')
    return page('码率、整体感知与目标误差分别看','100 步　/　直接输出与限长',html)

def task(s):
    num=s.base;rows1=[]
    listed=['L',G+'_cap',H+'_cap',V+'_cap',Z]
    def fmt(k,g):
        r=s.sub.get((k,g))
        return number(r['instance'])if r else '—'
    for k in listed:
        rows1.append([nice(k)]+[fmt(k,g)for g in ['全部','命中','漏检','不超过16像素','超过16像素']])
    miss=num['miss_n'];sm=num['small_n']
    html=lead(f'根据原始图上的 MSHNet 预测，{num["objects"]-miss} 个目标至少有一个像素命中，{miss} 个完全漏检。按面积另分组，{sm} 个目标的真值面积不超过 16 像素。以下按目标等权统计。')
    html+=head('不同目标的重建质量')
    html+=table(['方法','全部','原图命中','原图漏检','≤16 像素','>16 像素'],rows1,'',[4])
    html+=note('单位为 dB。编辑方法取限长方案。小目标分组与命中分组可以重叠。这里的命中只判断预测核心与真值的像素交集。')
    parts=[]
    for sub in ('不超过16像素','漏检'):
        x=s.sub.get((Z,sub))
        if x:parts.append(f'{sub}组相对 L 的逐目标增益为 {delta(x["instance_gain"])} dB'+(f'，区间 {span(x["inst_lo"],x["inst_hi"])}'if x['inst_lo']is not None else '，覆盖图像不足，未给区间'))
    html+=callout('。'.join(parts)+'。')
    html+=head('在重建图上重新运行 MSHNet')
    order=['input','A','L',G+'_cap',H+'_cap',V+'_cap',Z]
    html+=table(['输入','像素 IoU','精确率','召回率','目标命中','假阳性像素','对比度误差'],[
        [nice(k),number(r['iou'],2)+'%',number(r['precision'],2)+'%',number(r['recall'],2)+'%',
         f'{r["hit"]}/{r["count"]}',f'{r["fp"]:,}',number(r['contrast_mae'])]for k in order for r in [s.det[k]]],'tight',[6])
    a=s.det[Z]
    html+=para(f'Z 相对 L 的像素 IoU 变化为 {delta(a["iou_vs_L"])} 个百分点，95% 区间为 {ci(a,"iou_vs_L")}。Z 在原图已命中的目标中保持了 {a["saved"]} 个，在原图未命中的目标中又命中了 {a["recovered"]} 个。')
    html+=para(f'用目标与周边背景的灰度差度量局部对比度。Z 相对 L 的平均绝对误差变化为 {delta(a["contrast_mae_vs_L"])} 个灰度级，区间为 {ci(a,"contrast_mae_vs_L")}。数值为负表示误差降低。')
    html+=note('围绕每个真值连通域向外扩 3 像素，再去掉全部真值目标作为背景环带。检测输入为 8 位亮度重复三通道，原图参考直接使用原始 RGB。MSHNet 也用于提供编码提示，检测复查只作补充，不能据此推断其他检测器的表现。')
    return page('哪些目标得到了改善','目标分组　/　局部灰度与检测',html)

def support(s):
    tags=[k+'_raw'for k in methods]+[Z]
    loc=s.changes
    lz=loc[Z]
    html=lead(f'每张图有 {lz["y_n"]:,} 个主潜变量整数，分布在 16 × 16 的空间网格中。把预测框映射到网格，再向周边扩大一格，平均覆盖 {lz["near_area_pct"]:.2f}% 的空间位置。下表只核对原始输出，不含项目限长筛选。')
    html+=head('解码出的整数究竟改了多少')
    html+=table(['方法','主码改动','反量化改动','超先验改动','涉及网格数','框内占比'],[
         [nice(k),f'{r["y_integer_mean"]:,.1f}',f'{r["y_changed"]:,.1f}',number(r['z_integer_mean'],1),
          number(r['y_cells_mean'],1),f'{r["inside_box_pct"]:.1f}%'] for k in tags for r in [loc[k]]],'',[4])
    html+=note('改动数为每张图的平均值。调整量化步长时，即使整数不变，反量化后的幅值也可能改变。一个空间位置中的多个通道分别计数。')
    html+=head('落在预测框及相邻网格的主码改动占比')
    length=460
    svg='<svg viewBox="0 0 670 164">'
    line=153+length*lz['near_area_pct']/100
    for i,k in enumerate(tags):
        y=6+i*26;p=loc[k]['inside_near_pct']
        color='#087568'if k==Z else '#668fa5'
        svg+=f'<text x="2" y="{y+13}" font-size="13" fill="#1b3a4b">{nice(k)}</text><rect x="153" y="{y}" width="{length}" height="16" rx="2" fill="#eef3f6"/><rect x="153" y="{y}" width="{length*p/100}" height="16" rx="2" fill="{color}"/><text x="666" y="{y+13}" font-size="13" fill="{color}" text-anchor="end">{p:.1f}%</text>'
    svg+=f'<path d="M{line} 0 V133" stroke="#9e5c2d" stroke-width="1.4" stroke-dasharray="4 2"/><text x="{line}" y="151" fill="#8b5024" font-size="12" text-anchor="middle">网格面积占比 {lz["near_area_pct"]:.1f}%</text></svg>'
    html+=svg+note('每项按真实变化的主整数总数求比例。网格位置和像素感受野并不重合，一个位置的改动可以影响多个区域。该比例也不代表实际分配给目标的比特数。')
    html+=head('三个编码端目标')
    html+=para('<b>Gao</b> 在像素平方误差上乘质量图，前景系数为 1，背景为 0.04。用随机退火舍入优化主码与超先验，再比较固定步长和学习主步长的差别。')
    html+=para('<b>Li</b> 联合 Charbonnier、VGG 感知误差与局部 Gram 风格误差。硬量化的预计码率一旦超过目标，就提高码率惩罚。细化阶段不使用对抗项。')
    html+=para('<b>Z</b> 在量化整数上做局部搜索，超先验保持不变。每轮评估 16 个目标附近的修改和 8 个节码候选，最多 16 轮。额外试编码上限为 12 次，以实际文件长度验收。')
    return page('量化值改在了哪里','编码机制　/　空间位置',html)

def evidence(s):
    gao='https://proceedings.neurips.cc/paper_files/paper/2022/file/4f3820576130a8f796ddbf204c841487-Paper-Conference.pdf'
    supp=gao.replace('-Paper-','-Supplemental-')
    li='https://arxiv.org/pdf/2401.14007v2'
    xu='https://github.com/tongdaxu/pytorch-improving-inference-for-neural-image-compression/tree/62c9724ab75f94e92ec57c8db03deeaf8fcf6900'
    html=head('复现范围和迁移条件')
    html+=table(['项目','论文或公开实现','本次运行条件'],[
       ['清华与商汤','Gao 等，NeurIPS 2022。质量图、随机退火舍入、可学习主步长、超先验七档搜索。','迁移至项目 L 和 CompressAI Ballé 低码率模型。使用公开模型替代作者训练的主干。'],
       ['哈工大','Li 等，VCIP 2024。基于语义区域的失真、可变主步长与码率惩罚切换。','按第 II-C 节实现推理细化。未取得可核验的原始整套代码与权重，未重新训练其 HiFiC 与 ELIC 组合。'],
       ['前景提示','Gao 使用质量图。Li 使用交互式 SAM 分割。','统一使用 MSHNet 概率严格大于 0.5 的预测核心。L 的编码器接收 1.5 倍外包框，短边下限 16 像素。'],
       ['损失系数','Li 公布了训练损失系数，推理细节不完整。','细化沿用 10、1、80，使用 VGG16 三层特征。1∶0.2 方案用 0.05 和 8 切换，25∶1 方案用 0.25 和 40。']
    ],'left tight')
    html+=head('结果应如何使用')
    html+=para('主表按完整文件字节计费。A、L、Z 保持 FLX1 格式。自适应步长扩展 5 字节，解码器需要支持扩展协议。质量图在编码端产生，无需作为掩码另行发送。模型大小、编解码时间不折算为码率。')
    html+=para('统一的固定随机种子和确定性 CUDA 设置降低重复运行的波动。退火可能放大微小的数值差。比较时在同一设备、同一环境生成和解码所有文件。并行实测的耗时不能直接作为独占显卡时的速度。')
    html+=para('测试样本按预先固定的文件名哈希顺序排列。首批样本包含在全量中，不能合并计数。不同优化预算的比较均为单一工作点的结果。无法确认公开检测器在训练时是否接触过本测试集。')
    html+=head('核查原文与实现')
    entries=[
        ('01',link(gao+'#page=4','Gao 等 · Flexible Neural Image Compression via Code Editing'),link(supp+'#page=13','附录 C 的七档配置')+'，主文第 2.5 节式（8）。'+link(xu,'共同作者 Xu 的 SGA 程序')+'。'),
        ('02',link(li+'#page=2','Li 等 · Semantic Ensemble Loss and Latent Refinement for High-Fidelity Neural Image Compression'),'第 II-B 至 II-C 节式（2）、（5）至（7）和第 III-C 节图 4。'),
        ('03',link('https://arxiv.org/abs/2006.04240','Yang 等 · Improving Inference for Neural Image Compression'),link('https://github.com/ying-fu/MSHNet','MSHNet')+'　'+link('https://github.com/XinyiYing/BasicIRSTD','NUDT-SIRST 划分来源')+'　'+link('https://github.com/dingkeyan93/DISTS','DISTS 感知评估')+'。')]
    for no,title,text in entries:html+=f'<div class="paper"><b>{no}　{title}</b><div class="note">{text}</div></div>'
    return page('实验边界和复算依据','协议　/　文献',html)

def weights(s,root):
    cfg=next(f for f in (root/'tables/weights.json',l.base/'tables/weights.json')if f.exists())
    p=next(q for q in read(cfg)if q['n']==s.n)
    html=lead(f'在预先排序的前 {s.n} 张测试图上，只改变加权条件。MSHNet 预测核心平均覆盖 {p["p1"]:.3f}% 的像素。亮度差和感知特征的量纲不同，因此分别在各自方法内部比较。')
    html+=cards([(k,f'{p[a]:.2f}%','核心在权重总和中的平均占比')for k,a in [('前景与背景 5∶1','p5'),('前景与背景 25∶1','p25'),('Z 的分区权重','pZ')]])
    html+=head('把 Z 的权重图移到两种方法上')
    html+=para('用 W 表示换成与 Z 成比例的权重图。预测核心、向外膨胀一像素的区域、外包框及全图的系数分别为 0.8、0.18、0.02、0.002，覆盖同一像素时相加。核心与普通背景的比例为 501∶1。')
    line=[]
    for a,b,label in [(G,'W100_gao','Gao 调整 Δy'),(F,'W100_naive','Gao 固定步长'),(V,'W100_li','Li')]:
        for t,tip in [(a,'25∶1'),(b,'W')]:
            r=s[t+'_raw'];c=s[t+'_cap']
            comp=s.compare(a+'_cap',b+'_cap')
            line.append([label,tip,percent(r['rate_pct']),delta(r['target_gain']),delta(c['target_gain']),s.n-c['base_stream'],
                         span(comp['lo'],comp['hi'])if t==b else '—'])
    html+=table(['方法','权重','末步字节','末步增益','限长增益','实际换帧','换 W 的 95% 区间'],line,'tight',[1,3,5])
    html+=note('两个增益列均为相对 L 的目标像素 PSNR 变化。最后一列是对应方法在限长条件下 W 减 25∶1 的配对差值区间。权重总和占比不能等价为目标获得的梯度或比特占比。')
    html+=head('按哈工大图 4 复查前景与背景比例')
    li=[('L100_li10','1∶1'),(H,'1∶0.2'),('L100_li00','1∶0')]
    html+=table(['前景∶背景','末步字节','末步目标','末步背景','Δ DISTS ↓','限长目标','限长增益','沿用 L'],[
       [title,percent(r['rate_pct']),number(r['target']),number(r['bg']),delta(r['dists_delta'],5),
        number(b['target']),delta(b['target_gain']),b['base_stream']] for k,title in li for r,b in [(s[k+'_raw'],s[k+'_cap'])]],'tight',[1])
    cmp=s.compare('L100_li10_cap',H+'_cap')
    html+=callout(f'三组的低、高码率惩罚统一为 0.05、8。加入 1∶0.2 前景偏好后，限长目标 PSNR 相对全图权重 1∶1 变化 {delta(cmp["gain_db"])} dB，95% 区间 {span(cmp["lo"],cmp["hi"])}。')
    html+=note('本页为 100 步消融。Li 使用与论文相同的权重数值，图 4 使用的原始图片和交互式 SAM 分割已替换为本项目红外输入及预测。W 组为项目补充实验。')
    return page('提高前景权重能改变结果吗','消融　/　前景与背景权重',html)

def long_steps(s,root):
    html=lead(f'前 {s.n} 张图分别在第 100 步和第 2,000 步做实际编码。为单独观察优化时长，两种方法都固定超先验步长 Δz 为 1，调整主量化步长 Δy。两者采用同一随机日程，约第 700 步后开始降低温度。')
    sequence=[('Gao',G,'Lfull_gao'),('Li 1∶0.2',H,'Lfull_li02')]
    html+=head('直接看每次优化的最后一步')
    lines=[]
    for title,pre,post in sequence:
        for k,n in [(pre,'100'),(post,'2,000')]:
            a=s[k+'_raw']
            lines.append([title,n,number(a['median_dy']),percent(a['rate_pct']),number(a['target']),delta(a['target_gain']),
                          delta(a['bg_gain']),delta(a['dists_delta'],5)])
    html+=table(['方法','步数','Δy 中位','字节变化','目标 dB','Δ 目标','Δ 背景','Δ DISTS ↓'],lines,'tight',[1,3])
    html+=head('允许退回原图压缩文件时')
    lines=[]
    for title,pre,post in sequence:
        for k,n in [(pre,'100'),(post,'2,000')]:
            a=s[k+'_cap']
            js=s.info['notes'][k]['selected_steps']
            lines.append([title,n,percent(a['rate_pct']),number(a['target']),delta(a['target_gain']),ci(a),a['base_stream'],
                    sum(v for u,v in js.items()if int(u)>100)])
    html+=table(['方法','步数','字节变化','目标 dB','Δ 目标','95% 区间','沿用 L','选在 100 步后'],lines,'tight',[1,3])
    html+=note('各项变化与区间均相对首批的原始 L。短程有 7 次试编码，长程保留短程的全部候选，再加 200、500、700、701、1,000、1,500 和 2,000 步。选择只使用编码时可得的信息。')
    html+=head('同一图从短程改成长程的净变化')
    for title,pre,post in sequence:
        a=s.compare(pre+'_raw',post+'_raw');b=s.compare(pre+'_cap',post+'_cap')
        html+=para(f'<b>{title}</b>　末步目标质量变化 {delta(a["gain_db"])} dB，区间 {span(a["lo"],a["hi"])}。限长目标质量变化 {delta(b["gain_db"])} dB，区间 {span(b["lo"],b["hi"])}。')
    z=s[Z]
    html+=callout(f'供参照，同一批输入采用 Z 时，目标 PSNR 增益为 {delta(z["target_gain"])} dB，字节变化为 {percent(z["rate_pct"])}。Z 的搜索成本和梯度优化不同。')
    common=[]
    for name in ['short_long_gao','short_long_li']:
        group=rows(root/'checks'/(name+'.csv'))
        common.extend(group)
        assert len(group)==7*s.n and all(r['match']=='1'for r in group)
    html+=note(f'两种方法累计有 {len(common)} 个共同检查点，短程和长程的量化状态及码流全部一致。第六张图的 Gao 长程在 CUDA 中断后用普通模式从头复算，独立核过已保存的 9 个状态。')
    return page('优化到 2,000 步后，收益是否延续','优化预算　/　同输入配对',html)

def grid(s):
    arch=s.origin
    tag=arch+'7';hl=arch+'full_li02'
    assert arch in ('L','B')
    anchor='项目 L' if arch=='L' else '公开 Ballé'
    opts=[(arch,anchor),(tag+'_dz1','Gao · Δz 固定'),(tag+'_raw','Gao · 七档'),(hl+'_raw','Li · 1∶0.2')]
    html=lead(f'在 {anchor} 上用相同的 {s.n} 张红外输入，按清华论文附录 C 将 Δz 设成 2 的 −1.5 到 +1.5 次幂，每隔 0.5 取一个值。每张图共优化 14,000 步。Li 每张图优化 2,000 步。')
    html+=head('按原优化规则交付的文件')
    html+=table(['方法','实际 bpp','字节变化','目标 dB','目标增益','95% 区间','背景 dB','DISTS ↓'],[
          [t,number(a['bpp'],6),percent(a['rate_pct']),number(a['target']),delta(a['target_gain']),ci(a)if k!=arch else '—',
           number(a['bg']),number(a['dists'],5)]for k,t in opts for a in [s[k]]],'tight',[2])
    html+=note('七档取每档第 2,000 步硬量化后的估计率失真代价，再选代价最低的一档。固定 Δz 的行只取其中步长为 1 的档位。两种方法均对主量化步长做优化，计入额外 5 字节。')
    chosen=Counter(int(q['zidx'])for q in rows(s.p/'candidates.csv')if q['raw']=='1'and q['tag']==tag)
    assert sum(chosen.values())==s.n
    html+=head('Gao 选择了哪些超先验步长')
    html+=table(['Δz']+[number(2**(k/2),3)for k in range(-3,4)],[['选中张数']+[chosen[k]for k in range(-3,4)]])
    diff=s.compare(tag+'_dz1',tag+'_raw')
    html+=callout(f'七档相对 Δz 固定为 1 的目标 PSNR 变化为 {delta(diff["gain_db"])} dB，区间 {span(diff["lo"],diff["hi"])}，完整字节数变化 {percent(diff["bytes_pct"])}。')
    html+=head('加上项目的限长与整图误差规则')
    keys=[(tag+'_cap','Gao 七档 · 限长'),(hl+'_cap','Li · 限长')]
    if arch=='L':keys=[('Lfull_gao_cap','Gao 固定 Δz · 限长')]+keys+[(Z,'Z 整数搜索')]
    html+=table(['方法','实际 bpp','字节变化','目标 dB','目标增益','逐目标增益','背景增益','沿用原帧'],[
         [t,number(a['bpp'],6),percent(a['rate_pct']),number(a['target']),delta(a['target_gain']),
          delta(a['inst_gain']),delta(a['bg_gain']),a['base_stream']] for k,t in keys for a in [s[k]]],'tight')
    html+=note('每档最多保留 14 份试编码，七档最多 98 份。只交付一份。这里采用项目统一的预测加权误差、字节上限和整图 SSE 限制，故与原文的优化输出分列。')
    if arch=='B':
        html+=para('公开模型是 CompressAI 的 MSE quality 1 尺度超先验模型，训练 λ 约为 0.0018，论文 ROI 模型使用 0.0016。它与项目 L 的基础文件长度、结构、权重及码流格式不同。本页只在 Ballé 模型内部比较。')
    else:
        assert all(s[tag+'_dz1'][key]==s['Lfull_gao_raw'][key]for key in ('bytes','target','bg'))
        html+=para(f'单独运行的固定 Δz 方案与七档中的对应档位独立核对了 {14*s.n} 个节点。该页使用红外预测图替换原文演示的质量图。每张图只向解码端发送选中的档位，质量图留在编码端。')
    return page(anchor+' 上的完整七档搜索','2,000 步 × 7　/　实际文件',html)

def independent(s):
    dna=index(read(s.p/'dna.json'))
    centers={k:index(read(s.p/(k+'_centers.json')))for k in ('dna','detector')}
    assert list(dna)==list(s.det)
    assert all(abs(v['contrast_mae']-s.det[k]['contrast_mae'])<1e-9 for k,v in dna.items())
    html=lead(f'使用 DNANet 官方 ResNet-18 权重重新检测 {s.n} 张原图及其解码结果。DNANet 未参与提示图生成和码流选择。作者公布的训练和测试文件名分别与项目的 663 张和 664 张清单完全一致。')
    html+=head('换成 DNANet 复查')
    order=['input','input_gray','A','L',G+'_cap',F+'_cap',H+'_cap',V+'_cap',Z]
    html+=table(['输入','像素 IoU','相对 L','95% 区间','精确率','召回率','目标命中','假阳性像素'],[
        [nice(k),number(q['iou'],2),delta(q['iou_vs_L'],2)if k!='L'else '—',ci(q,'iou_vs_L')if k!='L'else '—',
            number(q['precision'],2),number(q['recall'],2),f'{q["hit"]}/{q["count"]}',f'{q["fp"]:,}']for k in order for q in [dna[k]]],'tight',[8])
    html+=note('像素 IoU、精确率和召回率以 % 表示，相对 L 的差值与区间以百分点表示。每种检测器分别比较自身在不同文件上的结果。解码后使用 8 位亮度三通道。目标命中按真值连通域内至少一个预测像素统计。')
    r=dna[Z]
    html+=callout(f'Z 相对 L 的 IoU 变化在 MSHNet 上为 {delta(s.det[Z]["iou_vs_L"])} 个百分点，在 DNANet 上为 {delta(r["iou_vs_L"])} 个百分点。DNANet 的目标命中数变化为 {r["hit"]-dna["L"]["hit"]:+d}，假阳性像素变化为 {r["fp"]-dna["L"]["fp"]:+d}。')
    html+=head('把命中改为质心距离小于 3 像素')
    html+=table(['检测器','文件','匹配目标','Pd3（%）','相对 L','未匹配区域','Fa3（每百万像素）'],[
         [label,nice(k),f'{r["match"]}/{r["objects"]}',number(r['pd3'],2),delta(r['delta_pd'],2),
             r['extra'],number(r['fa3'])] for lab,label in [('detector','MSHNet'),('dna','DNANet')] for k in ['A','L',Z] for r in [centers[lab][k]]],'tight',[2,5])
    html+=note('先最大化一对一匹配数量，再最小化总距离。Pd3 是匹配到的真值目标比例。Fa3 使用未匹配预测连通域的全部像素。该定义不与其他匹配规则下的论文指标直接对照。')
    html+=para('两套检测器都面向相同数据域。换检测器可以检查结果对特定网络的依赖，还需要其他数据集才能判断跨域表现。')
    return page('另一种检测器看到的重建结果','下游检测　/　独立于编码提示',html)

def weak(s):
    data=read(s.p/'context.json')
    select={(v['subset'],v['label']):v for v in data}
    low=select['低对比度','L'];part=select['低对比度且小','L']
    html=lead(f'把每个真值目标的原始平均亮度与周围 3 像素环带的平均亮度相减，取绝对值。以 664 张原图中所有目标的第 25 百分位为界，亮度差不超过 {low["cutoff"]:.3f} 级的目标进入低对比度组，并列项全部保留。')
    html+=cards([('低对比度目标',f'{low["objects"]} 个',f'分布在 {low["images"]} 张图上'),('低对比度且小',f'{part["objects"]} 个','面积不超过 16 像素'),('低对比度组原图漏检',f'{low["objects"]-low["hit"]} 个','目标内没有预测核心像素')])
    html+=head('在低对比度组中比较各方法')
    keys=['A','L',G+'_cap',F+'_cap',H+'_cap',V+'_cap',Z]
    html+=table(['方法','逐目标 dB','相对 L','95% 区间','像素汇总 dB','相对 A'],[
        [nice(k),number(v['instance']),delta(v['instance_vs_L']),ci(v,'instance_vs_L')if k!='L'else '—',
         number(v['target']),delta(v['instance_vs_A'])]for k in keys for v in [select['低对比度',k]]],'tight',[6])
    html+=note('相对 L 与相对 A 都是逐目标等权增益。论文方法使用 100 步限长方案。分组只用于观察选定文件的结果。各组共用所在图的完整压缩文件，没有单独编码目标。')
    html+=head('Z 的增益集中在哪些目标')
    labels=['低对比度','其余对比度','低对比度且小','低对比度命中','低对比度漏检','漏检且框内','漏检且框外']
    labels=[k for k in labels if (k,Z)in select]
    html+=table(['分组','张数','目标数','L 逐目标','Z 逐目标','Z 相对 L','95% 区间'],[
       [g,r['images'],r['objects'],number(select[g,'L']['instance']),number(r['instance']),delta(r['instance_vs_L']),
        ci(r,'instance_vs_L')] for g in labels for r in [select[g,Z]]],'tight',[0])
    if s.n==664:
        html+=callout('按检测核心统计，有 18 个目标完全没被预测掩码碰到。000928.png 的单像素目标恰好落在扩展框内，因此用项目之前的框覆盖口径，只剩 17 个目标落在框外。两种计数逐个目标核对过。')
    html+=note('低对比度分组的阈值只对本数据集有效。按包含相应目标的图像配对抽样，同图目标一起重采样。含该组目标的图像少于 5 张时省略区间。各行分组可重复。')
    return page('低对比度与漏检目标能否受益','任务重点　/　弱小目标',html)

def local(s,d):
    initial=read(d/'train_screen/screen.json')
    html=lead('把区域加权与超码率切换用于项目 L 的主整数编辑。超先验、步长和起点的活跃通道集合保持不变，使用亮度平方误差。下面的实验均为项目变体。')
    html+=head('在训练切分筛选，不看目标标注')
    html+=table(['方案','实际换帧','末步字节','限长字节','预测加权增益','预测核心增益'],[
          [nice(q['tag']),f'{q["used"]}/{q["images"]}',percent(q['raw_rate']),percent(q['rate']),
           delta(q['gain_proxy']),delta(q['core_gain_proxy'])]for q in initial],'tight',[2,4])
    html+=note('训练图按预测区域计算误差，用于方法筛选。预测加权误差使用 Z 的权重。预测核心只统计掩码内部。两列均换算成 dB，不能当作真值目标 PSNR。')
    html+=head('在相同测试图上改用真实目标评价')
    tags=['W100_naive','Project_Whole','Project_Local','Project_Switch','Project_STE','Zlocal']
    table_key=lambda k:k+('_cap'if k!='Zlocal'else '_raw')
    html+=table(['方法','末步字节','末步增益','限长字节','限长增益','95% 区间','沿用 L'],[
         [nice(k+'_raw'),percent(a['rate_pct']),delta(a['target_gain']),percent(b['rate_pct']),
          delta(b['target_gain']),ci(b),b['base_stream']] for k in tags for a,b in [(s[k+'_raw'],s[table_key(k)])]],'tight',[3,5])
    html+=note(f'首批 {s.n} 张重复使用相同权重和图像。W 表示把 Z 的空间权重用于固定步长的 Gao 方法。Z 直接使用此前按文件长度验收的唯一输出。其余各组运行 100 步。')
    html+=head('单独改变一项时的差别')
    base='Project_Switch_cap'
    for title,old in [('限制在预测框相邻网格','Project_Whole_cap'),('引入码率权重切换','Project_Local_cap'),('用随机退火替代直通估计','Project_STE_cap')]:
        r=s.compare(old,base)
        html+=para(f'<b>{title}</b>　相对{nice(old)}，限长目标 PSNR 变化 {delta(r["gain_db"])} dB，配对区间 {span(r["lo"],r["hi"])}。')
    q=s.compare(base,Z)
    html+=callout(f'Z 相对局部切换版的目标 PSNR 差值为 {delta(q["gain_db"])} dB，区间 {span(q["lo"],q["hi"])}，字节变化 {percent(q["bytes_pct"])}。')
    return page('缩小编辑区域后，退火的表现如何','项目实验　/　局部潜变量编辑',html)

def paired_search(s,train,first):
    sample=read(train/'joint_train'/'screen.json')
    scores=index(sample,'tag')
    stats=index(read(s.p/'budgets.json'),'tag')
    pk=[a for a in ('Zlocal','TControl18','TPair16','TLongZ','TPair32','TMix')if a in stats]
    summary=s.info['rows']
    title=lambda t:nice(t+'_raw')
    html=lead('原 Z 每轮提出 16 个目标附近的单点修改和 8 个节码修改。联合版先运行 12 个目标和 6 个节码候选，再用各自引起的亮度变化估算成对修改的作用，挑出 6 对重新解码。最终仍用实际文件验收。')
    html+=head('候选数相同，为什么会出现不同结果')
    html+=para('若两次单点修改的亮度变化分别为 u 和 v，假设它们可以相加，则联合修改的加权平方误差变化等于两项单点变化之和再加上 2Σwuv。交叉项可以让一对单独看并不理想的修改抵消部分误差。这个近似只用于预选。')
    html+=note(f'在 16 张训练图上，原 Z 和联合版的预测核心误差改善分别为 {delta(scores["TrainZ"]["core_gain_proxy"])} 和 {delta(scores["TrPair16"]["core_gain_proxy"])} dB。原 Z 的独立实现与旧实现输出逐字节一致。下表才使用测试标注。')
    html+=head(f'在 {s.n} 张图的真实文件上比较')
    html+=table(['方法','实际 bpp','目标 dB','相对 L','相对 Z','95% 区间','相对 Z 字节'],[
        [title(k),number(b['bpp'],6),number(b['target']),delta(b['target_gain']),delta(q['gain_db'])if q else '—',
         span(q['lo'],q['hi'])if q else '—',percent(q['bytes_pct'])if q else '—']for k in pk for b in [s[k+'_raw']]
        for q in [s.compare(Z,k+'_raw')if k!='Zlocal'else None]],'tight',[i for i,t in enumerate(pk)if t in ('TPair16','TPair32')])
    html+=note('所有结果都以 L 原始文件为各自图像的字节上限。95% 区间是相对 Z 的配对增益。二选一按预测误差在 16 轮的联合版和 Z 中选择，需完成两次搜索。')
    html+=head('实际搜索工作量')
    html+=table(['方法','平均轮数','候选次数','最终修改数','试编码均值','最多试编码','沿用 L'],[
       [title(t),number(r['mean_rounds'],1),number(r['mean_proposals'],1),number(r['mean_edits'],1),
        number(r['mean_attempts'],2),r['max_attempts'],r['reused']] for t in pk for r in [stats[t]]],'tight')
    a=first.compare('TControl18_raw','TPair16_raw')
    html+=callout(f'首批 {first.n} 张中，在每轮 18 个单点的基础上补入 6 个联合候选，目标 PSNR 变化 {delta(a["gain_db"])} dB，区间 {span(a["lo"],a["hi"])}。这个对照隔离了减少单点数量的影响。')
    html+=note('试编码只数原始基准帧以外的尝试。候选次数按实际经完整推理的候选计。二选一的轮数和候选次数不单列，两条分支的试编码次数相加。')
    return page('把两个整数改动放在一起评估','项目实验　/　联合修改',html)

def factorial(s):
    findings=read(s.p/'factorial.json')
    data={(x['scope'],x['metric'],x['comparison']):x for x in findings}
    comparisons=[('pair_16','16 轮时改为联合'),('pair_32','32 轮时改为联合'),('more_z','Z 延长至 32 轮'),('more_pair','联合延长至 32 轮'),('interaction','交互效应')]
    html=lead('按 16 与 32 轮两个上限、单点与联合两种候选构造方式做交叉比较。每轮完整前向的候选上限均为 24，每张图额外试编码上限均为 12。这里的增益均由各自的最终交付文件计算。')
    html+=head(f'配对差值与不确定性 · {s.n} 张')
    labels=['target_sse','instance_mse_sum','bg_sse','bytes']
    html+=table(['变化','目标增益','95% 区间','逐目标增益','背景增益','字节变化'],[
           [label,delta(a['change']),span(a['lo'],a['hi']),delta(b['change']),delta(c['change']),percent(d['change'])]
            for k,label in comparisons for a,b,c,d in [[data['all',m,k]for m in labels]]],'tight')
    html+=note('交互效应是 32 轮时的联合收益减去 16 轮的联合收益。对字节变化则计算两项相对比值的比。上表其余行分别只换候选组成或轮数。')
    r=read(s.p/'versus_Z.json')
    tags=[k for k in ('TPair16','TLongZ','TPair32','TMix') if k+'_raw'in s.rows]
    cut=next((a for a in r if a['scope']=='remaining'),None)
    if cut:
        html+=head('首批以外的样本是否延续同一方向')
        block={(row['scope'],row['method']):row for row in r}
        html+=table(['相对 Z','首批 32 张','其余 632 张','其余 95% 区间','改善图数','下降图数'],[
            [nice(k+'_raw'),delta(a['gain']),delta(b['gain']),span(b['lo'],b['hi']),b['win'],b['loss']] for k in tags
            for a,b in [(block['first32',k],block['remaining',k])]],'tight')
        html+=note('首批已用于判断是否值得扩大测试。其余 632 张在本次比较中单列。此前项目也使用过这些图片，不能把它们当成全新的外部验证集。')
    html+=head('逐目标看小目标与漏检目标')
    names=[Z]+[k+'_raw' for k in tags]
    def col(k,g):
        r=s.sub.get((k,g))
        return number(r['instance']) if r else '—'
    html+=table(['方法','全部','≤16 像素','核心命中','核心漏检','背景 dB'],[
        [nice(k),number(s[k]['instance']),col(k,'不超过16像素'),col(k,'命中'),col(k,'漏检'),number(s[k]['bg'])] for k in names],'tight')
    html+=note('本页所有目标组先逐目标求误差，再等权平均并换算 PSNR。结果包记录了联合版在两个预算下的全部共同轮次，延长搜索之前的轨迹必须逐项一致。')
    a=data['all','target_sse','pair_32'];b=data['all','target_sse','pair_16']
    html+=callout(f'在同为 16 轮的条件下，联合修改相对单点的差值为 {delta(b["change"])} dB。扩大至 32 轮后，差值为 {delta(a["change"])} dB。对照实际速度时，需要考虑联合版的额外筛选和分批解码。')
    return page('区分候选构造和搜索轮数的作用','项目实验　/　等候选上限',html)

def downstream(s):
    keys=['A','L',Z,'TPair16_raw','TLongZ_raw','TPair32_raw','TMix_raw']
    data={'MSHNet':s.det,'DNANet':index(read(s.p/'dna.json'))}
    html=lead('继续优化目标区域能否同时改善检测，需要将原图和解码输出交给相同的检测网络。MSHNet 提供编码器的提示，DNANet 仅用于复查。两者都不使用标注选择文件。')
    for lab,rec in data.items():
        html+=head(f'{lab}　·　{rec["L"]["n"]} 张测试图')
        html+=table(['方法','像素 IoU','相对 Z','95% 区间','命中目标','找回漏检','假阳性像素'],[
                [nice(k),number(r['iou'],2),delta(r['iou_vs_Zlocal_raw'],3)if k!=Z else '—',
                 ci(r,'iou_vs_Zlocal_raw')if k!=Z else '—',str(r['hit'])+'/'+str(r['count']),
                 r['recovered'],f'{r["fp"]:,}'] for k in keys if k in rec for r in [rec[k]]],'tight',[2])
    html+=note('IoU 用百分比，相对 Z 的变化和区间用百分点。找回漏检列只看原图的 MSHNet 提示核心未覆盖的真值目标，统计各检测器在重建图中命中的数量。一次重叠不代表质心已匹配。')
    q=max((k for k in keys if k in s.rows and k!='L'),key=lambda k:s[k]['target'])
    a,b=[rec[q]for rec in data.values()]
    html+=callout(f'在这组方案中，{nice(q)} 的目标像素 PSNR 最高。与 Z 相比，MSHNet 的 IoU 改变 {delta(a["iou_vs_Zlocal_raw"])} 个百分点，DNANet 改变 {delta(b["iou_vs_Zlocal_raw"])} 个百分点。')
    html+=para('表格里的目标命中和假阳性像素应同时查看。逐目标内的灰度接近原图，仍可能伴随轮廓、背景或阈值附近像素的变化。完整的质心判据与分组值见工作簿。')
    return page('进一步提高 PSNR 后，检测如何变化','项目实验　/　检测复核',html)

def rescue(folder):
    doc=read(folder/'rescue.json')
    c=Counter(doc['counts'])
    labels={'A':'原版 A','L':'项目 L','Z':'单点 16 轮','Pair32':'双点 32 轮','direct':'补充后搜索','selected':'二选一'}
    parts={'all':'全部','hit':'原命中','miss':'原漏检','small':'≤16 像素','recovered':'新增覆盖','uncovered':'仍未覆盖'}
    data=index(doc['summary'])
    groups={(r['subset'],r['label']):r for r in doc['groups']}
    assert c['triggered']<=data['Pair32']['n'] and max(c['recovered'],c['outside'])<=c['miss']
    html=lead('原提示来自 MSHNet。将 DNANet 在原扩展框之外预测到的完整连通域补入搜索，保持 L 的初始整数、超先验和逐图预算不变。新增提示是否覆盖目标，在确定输出后才用标注核查。')
    html+=cards([('触发补充的图',f"{c['triggered']} / {data['Pair32']['n']}",f"新增 {c['new_count']} 个连通域"),
        ('原漏检中新增覆盖',f"{c['recovered']} / {c['miss']}",f"原框外共有 {c['outside']} 个目标"),
        ('无目标重叠的新增区域',f"{c['empty']} / {c['new_count']}",f"新增 {c['added_px']} 像素，其中目标 {c['overlap_px']} 像素")])
    html+=head('全体图片　·　差值均相对原双点 32 轮')
    html+=table(['方法','实际 bpp','目标 dB','差值','95% 区间','背景 dB','改动图数'],[
        [label,number(x['bpp'],6),number(x['target']),delta(x['gain']),span(x['lo'],x['hi'],3),number(x['bg']),x['changed']]
        for k,label in labels.items()for x in [data[k]]],'tight',[3])
    html+=head('按目标等权　·　沿用原始 MSHNet 分组')
    html+=table(['分组','目标','原双点','补充后','二选一','二选一差值','95% 区间'],[
        [name,b['num'],number(b['instance']),number(d['instance']),number(a['instance']),delta(a['delta']),span(a['lo'],a['hi'],3)]
        for k,name in parts.items()if (k,'Pair32')in groups
        for b,d,a in [(groups[k,'Pair32'],groups[k,'direct'],groups[k,'selected'])]],'tight')
    a=data['selected']
    html+=callout(f"在 {c['triggered']} 张触发图中，二选一按补充提示的误差保留 {c['retained_secondary']} 次补充搜索。相对原双点 32 轮，{a['wins']} 张目标误差降低，{a['loss']} 张升高，全部文件合计变化 {a['bytes']-data['Pair32']['bytes']:+,} 字节。")
    html+=note('补充后搜索只跑一条路径。二选一为触发图运行两条路径，两种方案都需要第二个检测器。按图配对重采样 5,000 次，组内无可用目标的抽样不计入区间。新增覆盖只代表预测与标注相交。两个检测器都已参与此探索性方案，不能用作它的独立验证。')
    return page('第二个检测器能补回哪些漏检目标？','补充提示　/　探索性验证',html)

def external(folder):
    data=read(folder/'external.json')
    n=data['n'];by={(a['scope'],a['label']):a for a in data['summary']}
    diff={(a['scope'],a['ref'],a['label']):a for a in data['comparisons']}
    scope='all'if n==201 else 'first32'
    base=by[scope,'L']
    keynames={'A':'原版 A','L':'项目 L','Z16':'Z 16 轮','Z32':'Z 32 轮','Pair16':'联合 16 轮','Pair32':'联合 32 轮',
              'gao_raw':'Gao 直接','gao_cap':'Gao 限长','li02_raw':'Li 直接','li02_cap':'Li 限长'}
    html=lead('保持 NUDT-SIRST 的 L 权重、检测器和搜索规则，在公开 IRSTD-1K 原始 512 × 512 图像上重新运行。所有方法独立封包，目标与背景仍按完整图的亮度误差评测。')
    html+=head(f'整数搜索　·　{n} 张，{base["objects"]} 个目标，{base["pixels"]:,} 个目标像素')
    html+=table(['方法','实际 bpp','目标 dB','相对 L','逐目标 dB','背景 dB','漏检 dB','IoU %'],[
          [keynames[t],number(v['bpp'],6),number(v['target']),delta(a['target'])if t!='L'else '—',
             number(v['instance']),number(v['bg']),number(v['miss_psnr']),number(v['iou'],2)]
             for t in ('A','L','Z16','Pair16','Z32','Pair32')for v,a in [(by[scope,t],diff[scope,'L',t])]],'tight',[2,5])
    html+=note(f'原图中有 {base["miss"]} 个目标没有与预测核心重叠。漏检列按这些目标等权计算。MSHNet 在原图上的像素 IoU 为 {number(base["original_iou"],2)}%。检测时用 GPU 重算原图，与 CPU 生成的提示相差 {base["core_diff"]} 个像素。')
    html+=head('在固定轮数下更换候选，或在固定策略下延长搜索')
    changes=[('Z16','Pair16'),('Z32','Pair32'),('Z16','Z32'),('Pair16','Pair32')]
    html+=table(['变化','目标增益','95% 区间','逐目标增益','字节变化','改善 / 下降'],[
        [keynames[i]+' → '+keynames[j],delta(r['target']),ci(r),delta(r['instance']),percent(r['rate']),f'{r["wins"]} / {r["loss"]}']
        for i,j in changes for r in [diff[scope,i,j]]],'tight')
    html+=head('同一顺序首批 32 张的 100 步迁移试验')
    html+=table(['方法','目标 dB','相对 L','95% 区间','背景增益','字节变化','沿用 L'],[
        [keynames[t],number(v['target']),delta(a['target'])if t!='L'else '—',ci(a)if t!='L'else '—',delta(a['bg']),
         percent(a['rate']),v['reuse']if t!='L'else '—'] for t in ('L','gao_raw','gao_cap','li02_raw','li02_cap','Z16')
         for v,a in [(by['first32',t],diff['first32','L',t])]],'tight',[5])
    html+=note('Gao 可变主步长，Li 的前景与背景为 1∶0.2。表内的 95% 区间按图配对重采样。切分采用 BasicIRSTD 发布文件，目标像素总数与历史 3090 上数字命名的一版不同，所有结果均在本版单独复测。')
    return page('换到原生 512 像素的 IRSTD-1K','跨数据集　/　冻结参数',html)

def existing(*paths):
    return next((q for q in paths if q.exists()),None)

def complementary(folder):
    data=read(folder/'combination.json')
    n=data['n']
    scope='all' if n>32 else 'first32'
    tab=index([r for r in data['summary']if r['scope']==scope])
    by={(r['scope'],r['ref'],r['label']):r for r in data['paired']}
    def get(tag,ref='TPair32',subset=scope):return by[subset,ref,tag]
    pretty={'TPair32':'只用双点 32 轮','TLongZ':'只用单点 32 轮','Z16_32':'单点 16 或 32 轮',
       'Pair16_32':'双点 16 或 32 轮','either32':'两种 32 轮','integers':'四种整数搜索',
       'Pair32_papers':'双点 32 轮加论文候选','all':'全部候选'}
    html=lead(f'在相同的 {n} 张图上，能否通过多跑几套方法，再选一份文件提高目标保真度？我们先按原始 L 的字节和全图误差上限筛掉不可用的码流，只看预测加权误差做决定。选完后用文件校验值匹配独立解码得到的真值指标。')
    html+=head('同一张图只传输一个文件')
    html+=table(['允许的候选','总字节','目标 dB','逐目标 dB','换图数','差值 dB','95% 区间'],[
        [label,f"{v['bytes']:,}",number(v['target']),number(v['instance']),a['changed'],delta(a['target']),ci(a,d=3)]
        for k,label in pretty.items()for v,a in [(tab[k],get(k))]],'tight',[0])
    html+=note('差值以只用双点 32 轮的目标像素 PSNR 为参照。换图数表示最终文件与这份参照不同的图数，每组都允许沿用 L。两种 32 轮和四种整数搜索的编码开销都包含单点与双点两条路径。')
    paper=get('all','integers')
    html+=head('单独核对四组论文候选的贡献')
    html+=table(['范围','张数','改选论文','目标改善 / 下降','目标差 dB','95% 区间'],[
        [txt,v['n'],v['papers'],f"{a['wins']} / {a['loss']}",delta(a['target']),ci(a,d=3)]
        for q,txt in [('first32','最初 32 张'),('remaining','其余图像'),('all','全体')]
        for v in data['summary']if v['scope']==q and v['label']=='all'
        for a in [get('all','integers',q)]],'tight')
    html+=para('这一步在四种整数搜索上额外加入 Gao 可调和固定步长、Li 两种权重的候选。每种方法另外消耗 100 步退火和七次试编码。上表比较加入前后的目标变化，完整步长信令已经计入文件长度。')
    html+=callout(f"额外加入四组短程候选后，{n} 张里有 {tab['all']['papers']} 张采用它们的文件，目标 PSNR 合计改变 {delta(paper['target'])} dB。这里衡量的是额外候选在当前选择规则下的价值，无法据此推断换用其他损失、训练主干或码率的情况。")
    return page('多算几套候选有多少收益','扩展对照　/　逐图选择',html)

def stability(root,tab_name):
    strict=root/'checks'
    early=existing(root/'comparisons/early',root.parent/'checks')
    if not early or not (early/'Repeat100_compare.csv').exists():return None
    def describe(folder,name):
        h=rows(folder/(name+'.csv'))
        return f'{sum(int(r["exact"])for r in h)}/{len(h)}'
    counts=[('同样设置重新运行',describe(early,'Repeat100_compare'),describe(strict,'Repeat100_compare')),
            ('CUDA 图重复执行',describe(early,'Fast100_compare'),describe(strict,'Fast100_compare'))]
    html=lead('同一个模型、同一张图与同一个随机种子，也可能产生不同的量化决策。先确认计算路径的可重复性，再比较不同优化方法。按字节核对的是可交付文件和实际验收过的中间文件。')
    html+=head('同一块 4090 上重复首张图')
    html+=table(['复查方式','普通 CUDA','确定性 CUDA'],counts)
    actual=[describe(strict,'Repeat100_'+k)for k in ('000200','000820')]
    html+=note('每张图的四种退火配置各保留七个节点。主表启用确定性算法，固定 cuBLAS 工作区，关闭 TF32 与 cuDNN 自动调优。后两张图在确定性设置下另行复核，分别为 '+'、'.join(actual)+' 份逐字节一致。')
    folder=existing(root/'comparisons',l.base/'tables')
    if folder:
        data={k:index(read(folder/k/'compare.json'))for k in ('CUDA32','CPU16')if (folder/k/'compare.json').exists()}
        if data:
            html+=head('对照相同输入的直接输出')
            seq=['L',G+'_raw',F+'_raw',H+'_raw',V+'_raw',Z]
            hdr=['方法'];grid=[]
            for k in data:
                dev='普通 GPU' if k=='CUDA32'else 'CPU'
                hdr.extend([dev+' 相同',dev+' 质量差',dev+' 字节差'])
            for t in seq:
                cells=[nice(t)]
                for rec in data.values():
                    r=rec[t];cells.extend([f'{r["same_packets"]}/{r["n"]}',delta(r['delta_db']),percent(r['delta_pct'])])
                grid.append(cells)
            html+=table(hdr,grid,'tight')
            html+=note('以同批确定性 4090 结果为参照。质量差为目标像素 PSNR 差，单位 dB。相同表示码流逐字节一致。这里只比较设备与运行设置，样本不加入主表。')
        f=existing(folder/('cross_'+tab_name)/'hardware.csv')
        if f:
            hw=rows(f)
            html+=head('历史 3090 与当前 4090')
            html+=table(['方法','图数','相同文件','3090 总字节','4090 总字节','目标 PSNR 变化'],[
              [r['group'],r['n'],r['identical'],f"{int(r['a_bytes']):,}",f"{int(r['b_bytes']):,}",delta(float(r['delta']),6)]for r in hw],'tight')
    html+=callout('算术编码依赖离散概率表，微小的浮点差异可能改变整个主码流。在同一云电脑的 CPU 上，线程从 1 改成 2 也出现过同整数、同长度、不同码流。独立解码须匹配原模型、运行栈和线程。异机通过保存的整数重封装仅用于数值复核。')
    cases=[d for d in sorted(strict.glob('interrupted_*'))if d.is_dir() and
           ((strict/(d.name+'_overlap.log')).exists() or (strict/('retry_'+d.name[12:]+'.log')).exists())]
    if cases:
        count=sum(len(list(d.glob('*.npz')))for d in cases)
        html+=note(f'发生 CUDA 异常后，关闭图加速从头独立复算。已完成 {len(cases)} 次断点核对，合计 {count} 组已存量化状态均与复算一致。详见 GPU.md 和 checks 中的日志。')
    return page('码长相同，文件也会相同吗','复算　/　环境敏感性',html)

def throughput(root):
    data=rows(root/'checks/timing_summary.csv')
    n=int(data[0]['n'])
    backup=rows(root/'checks/timing_frames.csv')
    assert all(int(x['n'])==int(x['exact'])==n for x in data)
    packets=sum(int(x['candidates'])for x in backup)
    html=lead(f'在同一张 RTX 4090 上，停止其他实验计算后单独计时。先用一张图预热，再对相同的 {n} 张图逐图轮换各方法的运行次序。对照测试阶段实际生成的文件，含预热图共 {packets:,} 份候选逐字节相同。')
    html+=head('每幅图花费多少秒')
    html+=table(['方法','平均','中位数','最短','最长','搜索均值','完整复现'],[
         [nice(a['tag']+'_raw')]+[number(float(a[f]))for f in ('wall_mean','wall_median','wall_min','wall_max','search_mean')]+[f'{a["exact"]}/{n}']for a in data],'tight')
    html+=note('完整时间包括输入、优化、写盘、试编码、解码检查和回退。提示图已缓存。模型加载、检测器、首次图采集、DISTS 与标注评测另计。搜索均值保留各实现内部日志口径，方法之间以完整耗时比较。')
    vals={r['tag']:float(r['wall_mean'])for r in data}
    total=max(vals.values())
    html+=head('时间相对于 Z 的倍数')
    html+='<svg width="100%" viewBox="0 0 656 '+str(len(vals)*27+10)+'" role="img" aria-label="各方法端到端平均耗时">'
    for j,(k,t) in enumerate(vals.items()):
        y=8+j*27;w=398*t/total
        fill='#10736a'if k in ('Zlocal','TPair16','TPair32','TLongZ')else '#516c84'
        html+=f'<text x="0" y="{y+12}" fill="#183952" font-size="12">{nice(k+"_raw")}</text>'
        html+=f'<rect x="151" y="{y}" width="{w:.2f}" height="14" rx="2" fill="{fill}"/><text x="{160+w:.2f}" y="{y+12}" font-size="12" fill="#183952">{t/vals["Zlocal"]:.2f} 倍</text>'
    html+='</svg>'
    html+=callout('独立计时运行的是每个方法的完整实现。联合版分别生成单点和双点候选，需要分批推理。增加轮数也会增加计算开销。这里没有把多个预算共享同一段搜索时节约的计算时间计入任何独立方法。')
    html+=note('用于计时的 100 步版本包含七个试编码节点。2,000 步和完整七档没有用简单倍数外推。数字仅对应这批 256 × 256 输入和当前实现。')
    return page('多付出了多少编码时间','开销　/　单进程实测',html)

def tails(s,other):
    def stats(a):
        return {(row['control'],row['label']):row for row in read(a.p/'robustness.json')}
    values=stats(s)
    targets=[G+'_cap',F+'_cap',H+'_cap',V+'_cap',Z]
    if other and other.n==s.n and (other.p/'robustness.json').exists():
        values.update(stats(other))
        targets+=[m+'_raw'for m in ('TPair16','TLongZ','TPair32','TMix') if m+'_raw'in other.rows]
    z=values['L',Z]
    html=lead(f'将 {z["objects"]} 个真值连通域一一配对，先对每个目标分别计算两种重建的 PSNR 差值。这样能看出典型目标经历了什么，以及总体有收益时仍有多少目标受损。')
    html+=head('相对 L 有多少目标改善或下降')
    html+=table(['方法','10% 分位','中位数','90% 分位','提升 ≥1','下降 ≥1','提升 ≥3','下降 ≥3'],[
        [nice(k),delta(r['p10'],2),delta(r['p50'],2),delta(r['p90'],2),r['improved'],r['worse'],r['improved_3'],r['worse_3']]
        for k in targets for r in [values['L',k]]],'tight',[4])
    html+=note('分位数和阈值单位为 dB，最右四列单位为个。每个目标独立计算后排序，下降列统计损失达到对应幅度的目标。限长的 Gao 和 Li 均使用 100 步版本。')
    html+=head('如果去掉一张最有影响的图')
    html+=table(['方法','全部目标像素增益','去掉一张后的范围','最大改变量','该图文件名'],[
        [nice(k),delta(r['gain']),span(r['min_omit'],r['max_omit'],3),number(r['largest_shift']),r['influential']]
        for k in targets for r in [values['L',k]]],'tight',[4])
    html+=note(f'轮流去掉 {s.n} 张图中的一张，重新汇总剩余全部目标像素的误差。这里给出全部删一结果的范围。此项敏感性检查独立于按图重采样的置信区间。')
    html+=callout(f'Z 相对 L 有 {z["improved_3"]} 个目标改善至少 3 dB，{z["worse_3"]} 个下降至少 3 dB。对逐图汇总结果影响最大的是 {z["influential"]}，去掉它后总体增益改变 {number(z["largest_shift"])} dB。')
    html+=note('可在 robustness.csv 中切换 A、L、Z 等参照，在 tails.csv 中按文件名和连通域编号查看变化最大的目标，再用交互图核查原图和重建。')
    return page('平均增益能代表多少目标','稳定性　/　逐目标与逐图复核',html)

def local_budget(path,compare):
    stats=read(path/'pooled.json')
    values=index(stats['rows'],'method')
    keys=['Project_Whole','Project_Local','Project_Switch','Project_STE','W100_naive','papers','papers_Z']
    legend={'papers':'五种项目变体','papers_Z':'五种变体与 Z'}
    html=lead(f"将首批 {stats['n']} 张的 L 文件合计 {stats['max_bytes']:,} 字节作为预算。每张可从七个优化节点和起始帧中选择，整图平方误差仍不超过原文件的 1.01 倍。此处只改变预算的分配范围。")
    html+=head('逐图限长与整批限长')
    html+=table(['候选来源','逐图 dB','整批 dB','变化 dB','背景变化','总字节','超长图数'],[
        [legend.get(t,nice(t+'_raw')),number(a['target']),number(b['target']),delta(b['frame_gap']),
         delta(b['bg_gain']),f"{b['bytes']:,}",b['over']]
        for t in keys for a,b in [(values[t+'_frame'],values[t+'_batch'])]],'tight',[2,6])
    html+=note('逐图和整批均为目标像素 PSNR。变化列为整批减逐图，背景变化相对 L。最后两行任选一种已生成的真实文件。五种变体包括全图活跃通道、局部固定权重、切换权重、直通估计和使用相同权重的 Gao 固定步长。')
    html+=head('相同输入的搜索参照')
    html+=table(['策略','目标 dB','逐目标 dB','背景 dB','总字节','大于 L 的图'],[
        [name,number(v['target']),number(v['instance']),number(v['bg']),f"{v['bytes']:,}",v['longer']]
        for name,k in [('L 原始','L'),('Z 16 轮',Z),('双点 16 轮','TPair16_raw'),('双点 32 轮','TPair32_raw')]
        for v in [compare[k]]],'tight',[1,3])
    gap=lambda tag:values[tag]['target']-values['Zlocal']['target']
    html+=callout(f"局部切换版相对原 Z，逐图时差 {delta(gap('Project_Switch_frame'))} dB，整批时差 {delta(gap('Project_Switch_batch'))} dB。整批版本有 {values['Project_Switch_batch']['over']} 张必须借用其他图片节省的字节。")
    html+=note('整批分配依赖这一组图片的组成。这里只报告这一批次的观测值。重采样整批策略需要对每一批次重新解背包问题。')
    return page('整批共享预算能缩小差距吗','项目实验　/　局部退火的码长限制',html)

def pooled(sets):
    html=lead('逐图限长会丢弃所有比原帧多一个字节的候选。对能提前看到一批图的编码器，可以借用其他图片省下的字节。这里分别测试两种分配方式，保留相同的候选、预测权重和完整解码检查。')
    html+=para('每张图都保留原帧，并要求整图平方误差不超过原帧的 1.01 倍。按整数字节做分组背包，最小化整批预测加权误差之和。先保存决策，再用标注评分。这个离线分配实验由本项目补充。')
    summary=[]
    for key,p in sets:
        d=read(p/'pooled.json')
        anchor='公开 Ballé'if d['arch']=='B'else '项目 L'
        stats=index(d['rows'],'method');methods=[t[:-6]for t in stats if t.endswith('_batch')]
        titles={'papers':'两篇候选合并','papers_Z':'再加入 Z','B7':'Gao 七档','L7':'Gao 七档','Lfull_gao':'Gao 固定 Δz','Bfull_li02':'Li 1∶0.2','Lfull_li02':'Li 1∶0.2'}
        html+=head(f'{anchor}　·　{d["n"]} 张，起点 {d["max_bytes"]:,} 字节')
        html+=table(['可选方案','逐图增益','整批增益','两者差值','背景变化','总字节差','超原帧张数'],[
            [titles.get(m,nice(m+'_raw')),delta(u['target_gain']),delta(v['target_gain']),delta(v['frame_gap']),delta(v['bg_gain']),f'{-v["slack"]:,}',v['over']]
            for m in methods for u,v in [(stats[m+'_frame'],stats[m+'_batch'])]],'tight',[len(methods)-1])
        r=stats['papers_batch']
        summary.append((anchor,d,stats,r))
    anchor,d,s,r=summary[-1]
    source=json.loads(r['source_counts'])
    if 'papers_Z_batch'in s:
        merged=s['papers_Z_batch'];chosen=json.loads(merged['source_counts']).get('Zlocal',0)
        html+=callout(f'{anchor} 这批图单用 Z 的目标增益 {delta(s["Zlocal"]["target_gain"])} dB。和论文候选合并后获得 {delta(merged["target_gain"])} dB，其中 {chosen} 张选了 Z。该比较计入实际传输的文件，但组合方法需要先生成所有候选。')
    else:
        html+=callout(f'两篇方法同时参加整批分配后，{source.get("B7",0)} 张选用 Gao，{source.get("Bfull_li02",0)} 张选用 Li，{source.get("base",0)} 张保留原帧。目标 PSNR 相对起点为 {delta(r["target_gain"])} dB，背景为 {delta(r["bg_gain"])} dB。单张最多增加 {r["extra"]} 字节。')
    html+=note('单位为 dB。背景变化、字节差、超原帧张数均针对整批分配的输出，相对该主干起点。所有字节差均不大于零。由于该分配将同批图像的选择关联起来，本页只列出实测差值。')
    if len(sets)==1:
        group='papers_Z_batch'if 'papers_Z_batch'in s else 'papers_batch'
        info=[q for q in rows(p/'decisions.csv')if q['group']==group]
        amounts=[int(q['relative'])for q in info]
        levels=sorted(amounts)
        hi=max(1,max(map(abs,levels)))
        borrowed=sum(max(0,k)for k in levels)
        saved=-sum(min(0,k)for k in levels)
        html+=head('哪些图在使用额外的字节')
        html+='<svg width="100%" viewBox="0 0 660 120" role="img" aria-label="单图字节数变化按从小到大排列">'
        html+='<path d="M38 54H646" stroke="#92a2aa" fill="none"/>'
        for i,num in enumerate(levels):
            c='#be613a'if num>0 else '#08796f'
            h=abs(num)*43/hi;w=605/len(levels)
            html+=f'<rect x="{38+i*w:.2f}" y="{54-h if num>0 else 54:.2f}" width="{w*.87 if w>2 else w:.2f}" height="{h:.2f}" fill="{c}"/>'
        for y,num in ((14,hi),(57,0),(100,-hi)):
            html+=f'<text x="32" y="{y}" text-anchor="end" font-size="10" fill="#405766">{num:+d}</text>'
        html+='<text x="38" y="116" font-size="11" fill="#08796f">减少的字节</text><text x="646" y="116" text-anchor="end" font-size="11" fill="#a34521">增加的字节</text></svg>'
        html+=note(f'合并候选后，把各图相对原帧的完整字节差由小到大排列。{sum(q<0 for q in levels)} 张共省下 {saved:,} 字节，{sum(q>0 for q in levels)} 张共增加 {borrowed:,} 字节。中间有 {sum(q==0 for q in levels)} 张文件大小相同。')
        html+=head('两种上限分别适合哪些场景')
        html+=para('如果卫星链路、设备缓存或协议要求每张图有独立上限，逐图验收能直接满足约束。当数据在内存中成批处理时，可以把省下的空间留给更难编码的图。运行时仍然需要生成和验证候选，字节预算相同并不意味着耗时相同。')
        html+=para('整批目标只使用预测误差。真实标注区域的目标 PSNR 有可能下降，表中也会保留这样的结果。分组背包只对给定的有限候选和当前目标做精确选择。')
    return page('让图像之间共享字节预算','项目实验　/　整批分配',html)

def author(d):
    images=read(d/'audit.json')
    assert len(images)==2 and all(q['max_abs_diff']==0 and q['best']=='initial'for q in images)
    names=['红外 001114','Kodak 01']
    html=lead('清华论文共同一作徐通达公开了部分随机退火舍入程序。我们运行其中的优化核心，采用全图均方误差、固定量化步长和公开 Ballé 模型。两张图各优化 2,000 步，单独检查概率估计与实际字节是否一致。')
    html+=head('先看作者程序的估计和补充封包的实测')
    lines=[]
    for label,q in zip(names,images):
        for name,p,e,r,b in [('起点','init_rgb','init_est','initial_bpp','initial_bytes'),
            ('编辑后','edited_rgb','last_est','edited_bpp','edited_bytes')]:
            lines.append([label,name,number(q[p]),number(q[e],6),number(q[r],6),f'{q[b]:,}',percent(100*(q[r]/q[e]-1),1)])
    html+=table(['图片','状态','全图 dB','估计 bpp','实测 bpp','总字节','实测超出'],lines,'',[1,3])
    html+=note('全图列使用 RGB PSNR。概率估计沿用公开实现。真实封包是本项目的补充实验，使用零中心超潜变量量化、BXA1 文件头及模型对应的熵编码。两列口径有差异，包括文件头、有限精度码表及尾部符号成本。')
    html+=head('保持主潜变量整数不变，重新选择超先验')
    html+=para('在这个零均值尺度超先验模型中，超先验通过尺度参数影响主码所需的字节数。解码器得到相同的主整数后，会输出相同的像素。我们保留编辑后的主整数，分别用编辑后的超先验、初始超先验、从新主整数和从新浮点主码重新分析的超先验，独立编码并回读。')
    html+=table(['图片','超先验字节','换回起点后','整帧字节','重封装后','节省比例','最大像素差'],[
        [t,f'{q["edited_z"]:,}',f'{q["best_z"]:,}',f'{q["edited_bytes"]:,}',f'{q["best_bytes"]:,}',
         f'{100*(1-q["best_bytes"]/q["edited_bytes"]):.1f}%','0']for t,q in zip(names,images)],'tight')
    html+=callout('在这两个样例中，初始超先验的总文件最小。重封装保留了编辑后的全部像素，但文件长度仍然高于未经编辑的原图压缩结果。优化中估计的码率无法代替实际码流的字节核算。')
    html+=head('这个检查能说明什么')
    html+=para('公开实现使用连续超潜变量来估计部分码率，实际码表对离散符号收费。若部分符号落到概率很小的尾部，码表的成本也会变化。此处同时存在多项口径差异，两张样例不足以分离每项原因。')
    html+=para('这项复查仅针对基础 SGA 与公开 Ballé 主干。Gao 的质量图和七档搜索另行评测。项目 L 的熵模型有自己的上下文与中心化约定，不能据此断定替换超先验后也能保留像素。Kodak 样例不计入任何红外汇总。')
    return page('为什么要核对编码后的字节','公开代码　/　两张图逐字节复查',html)

def write(root,tab,name):
    import examples
    s=Data(root/'tables'/tab)
    pages=[overview(s),tradeoffs(s),task(s),examples.sheet(s),support(s)]
    if (s.p/'context.json').exists():pages.insert(3,weak(s))
    if (s.p/'dna_centers.json').exists():pages.insert(4,independent(s))
    ready=lambda name:(root/'tables'/name/'details.json').exists()
    get=lambda name:Data(root/'tables'/name)
    if ready('long32'):pages.append(long_steps(get('long32'),root))
    for key in ['grid32','balle32']:
        if ready(key):pages.append(grid(get(key)))
    group_sets=[(k,root/'tables'/k)for k in ('poolB','poolL','pool664') if (root/'tables'/k/'pooled.json').exists()]
    if group_sets:pages.append(pooled(group_sets[:2]))
    if len(group_sets)>2:pages.append(pooled(group_sets[2:]))
    if ready('weights32'):pages.append(weights(get('weights32'),root))
    if ready('local32'):pages.append(local(get('local32'),root/'tables'))
    if (root/'tables/poolLocal/pooled.json').exists()and ready('factor32'):
        pages.append(local_budget(root/'tables/poolLocal',get('factor32')))
    joint=None
    if ready('joint32') and (root/'tables/joint32/budgets.json').exists():
        joint=next(get(t)for t in ['joint664','factor32','joint32']if (root/'tables'/t/'budgets.json').exists())
        if joint.n==s.n and (joint.p/'factorial.json').exists():pages.insert(0,decision(s,joint,root))
        pages.append(paired_search(joint,root/'tables',get('joint32')))
        if (joint.p/'factorial.json').exists():pages.append(factorial(joint))
        if (joint.p/'dna_centers.json').exists() and hasattr(joint,'det'):pages.append(downstream(joint))
    plain=next((get(k)for k in ('simple664','simple32')if (root/'tables'/k/'original_a.json').exists()),None)
    direct=next((get(k)for k in ('direct32','aG32')if (root/'tables'/k/'original_a.json').exists()),None)
    additions=[a_summary(s,joint,plain)]
    if direct:additions.append(direct_page(direct,get('paired32')))
    if plain:additions.append(one_pass(plain))
    import fast_report
    pages=fast_report.pages(root)+additions+pages
    portfolios=next((root/'tables'/k for k in ['combine664','combine32']if (root/'tables'/k/'combination.json').exists()),None)
    if portfolios:pages.append(complementary(portfolios))
    if (root/'tables/rescue/rescue.json').exists():pages.append(rescue(root/'tables/rescue'))
    if (s.p/'robustness.json').exists():pages.append(tails(s,joint))
    outside=next((root/'tables'/k for k in ['external201','external32'] if (root/'tables'/k/'external.json').exists()),None)
    if outside:pages.append(external(outside))
    if (root/'checks/timing_summary.csv').exists():pages.append(throughput(root))
    stab=stability(root,tab)
    if stab:pages.append(stab)
    author_data=next((d for d in (root/'tables/author',l.base/'tables/author') if (d/'audit.json').exists()),None)
    if author_data:pages.append(author(author_data))
    pages.append(evidence(s))
    l.export(name,'红外目标压缩与真实码流测评',pages)
    l.render(name)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--path',default='gpu/validated')
    a.add_argument('--table',default='main664')
    a.add_argument('--name',default='report')
    opt=a.parse_args()
    write(l.base/opt.path,opt.table,opt.name)
