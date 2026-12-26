"""Report directly from the last complete A comparison. No result is extrapolated."""
from report import read,number,delta,percent,ci,lead,para,note,head,callout,table,cards,page,l,short
from pathlib import Path
import argparse

def source(root):
    tables=root/'tables' if (root/'tables').is_dir() else root
    return next((tables/t for t in ['phase664','budget664']if (tables/t/'filtered.json').exists()),None)

def db(root):
    doc=read(source(root)/'filtered.json')
    assert doc['images']==664
    comparisons={(r['scope'],r['label'],r['reference']):r for r in doc['comparisons']}
    return doc,lambda key,ref='A',scope='all':comparisons[scope,key,ref]

def principal(root):
    doc,get=db(root)
    r=get('BudgetBlock');after=get('BudgetBlock',scope='remaining')
    assert r['bytes']==570804 and r['miss_n']==18
    info=lead('NUDT-SIRST 全部 664 张。编码器从 MSHNet 预测中定位小目标，每个连通域用 5 字节传局部亮度残差。通过减少预测区外的少量主潜变量系数，抵消大部分附加开销。')
    info+=cards([('目标像素 PSNR',delta(r['target_gain'])+' dB','配对 95% 区间 '+ci(r,d=3)),('全组文件长度',percent(r['rate_pct'],3),f"共 {r['bytes']:,} 字节，比 A 多 {r['bytes']-get('A')['bytes']:,}"),('目标改善图像',f"{r['improved']} / {r['n']}",f"{r['worse']} 张目标误差增加")])
    info+=head('同一 A 主干，分别改变传输内容和解码过程')
    labels=['A','Blind','One','Three','Guided','Block','Slim','Aligned','AlignedNet','BudgetBlock']
    if doc.get('fold'):labels+=['Fold','BudgetFold']
    info+=table(['方法','实际 bpp','字节变化','目标 dB','增益','逐目标增益','背景变化'],
       [[short(k),number(q['bpp'],6),percent(q['rate_pct'],3),number(q['target']),delta(q['target_gain']),delta(q['instance_gain']),delta(q['bg_gain'])] for k in labels for q in [get(k)]],'tight',[0,5,9])
    info+=note('质量差均相对同卡原版 A，单位为 dB。目标像素按总平方误差汇总。逐目标先对每个目标求 MSE，再等权汇总并转 dB。始终按收到的完整帧计费，包含头部、地址和残差。')
    info+=head('先看代价再判断适用性')
    info+=para(f"背景量化加误差块后，{r['longer']} 张文件变长、{r['shorter']} 张变短、{r['same']} 张不变。总量接近不保证逐图等长。未调背景的误差块使字节增加 {get('Block')['rate_pct']:.3f}%，对核心漏检组的逐目标变化为 {delta(get('Block')['miss_gain'])} dB。")
    info+=callout(f"首 32 张参与方法探索。后 632 张单列时，背景量化加误差块相对 A 提高 {after['target_gain']:.3f} dB，字节变化 {percent(after['rate_pct'],3)}。本项目多次查看过同一测试集，仍需独立外部数据。")
    return page('接近原版总码率时的目标质量','不搜索的编码方案　/　664 张',info)

def isolate(root):
    doc,get=db(root)
    table_rows=[]
    for i,j in [('Blind','A'),('Guided','Three'),('AlignedNet','Aligned'),('Block','Three'),('BudgetBlock','Aligned'),('BudgetBlock','Block')]:
        a=get(i,j)
        table_rows.append([short(i),short(j),percent(a['rate_pct'],3),delta(a['target_gain']),ci(a,d=3),delta(a['bg_gain'])])
    s=lead('三点与误差块给每个连通域同样的字节数。只读解码卷积不改变码流，因此可用相同文件区分卷积、编码方式和背景量化的贡献。')
    s+=head('后面各列均为左列方案减去参照方案')
    s+=table(['方案','参照','字节变化','目标 dB','目标 95% 区间','背景 dB'],table_rows,'tight',[3,4])
    s+=note('按图配对重采样 5,000 次。区间反映样本变动，不包含模型重训的随机性。最后一行改变主层量化，前五行均按图等长。')
    s+=head('为什么同样的 3 字节能覆盖更多误差')
    s+=para('先用量化后的上下文在编码端做一次图像合成。三点法只写入少数位置的误差。误差块以局部绝对误差和定位，预测区域至多 20 像素时，发送 3×3 内 9 个两位等级。更大时用去角的 5×5 网格、21 个符号位和共享幅值。解码器只做一次主层合成，按位置累加亮度增量，再限制到 0 至 255。')
    s+=para('拟合阈值只看 663 张训练图。额外的 36,460 参数卷积同样训练 100 轮，使用第 100 轮。该版本解码卷积降低总体目标 PSNR，不能据此推断所有解码增强都无效。')
    s+=head('从实际封包核算字节')
    ordinary=get('A')['bytes']; slim=get('Slim')['bytes']
    cost=next(q for q in doc['overhead'] if q['mode']=='block_matched')
    s+=table(['主层','主层字节','地址与数据','计数','合计','相对 A'],
        [['A',f'{ordinary:,}',0,0,f'{ordinary:,}',0],['背景量化',f'{slim:,}',0,0,f'{slim:,}',f'{slim-ordinary:+,}'],
        ['背景量化 + 误差块',f'{slim:,}',f"{cost['components']:,} × 5",664,f"{cost['bytes']:,}",f"{cost['bytes']-ordinary:+,}"]],'tight',[2])
    s+=note('主潜变量保护区外将绝对值小于 0.508 的项置零。宽度 0.008 在前 96 张训练图校准。每个域 2 字节地址与 3 字节数据，每图另付 1 字节计数。单一工作点未做 BD-rate 估计。')
    return page('分离侧信息、解码卷积与背景量化的影响','等长消融　/　字节核算',s)

def subgroup(root):
    doc,get=db(root)
    d={(r['label'],r['detector']):r for r in doc['detection']if r['scope']=='all'}
    labels=['A','Blind','Three','Block','Slim','Aligned','BudgetBlock']
    if doc.get('fold'):labels+=['Fold','BudgetFold']
    s=lead('同一组 945 个 GT 连通目标中，368 个面积至多 16 像素。MSHNet 概率严格大于 0.5 的区域用于编码，18 个目标与该区域没有交集。两组可能重叠。')
    s+=table(['方法','小目标 dB','变化','漏检 dB','变化','漏检 95% 区间'],
       [[short(k),number(a['small_psnr']),delta(a['small_gain']),number(a['miss_psnr']),delta(a['miss_gain']),ci(a,'miss',3)]for k in labels for a in [get(k)]],'tight',[0,3,6])
    s+=note('本表采用逐目标等权口径。历史扩框后未覆盖的 17 个目标与本页按核心判定的 18 个分母不同。漏检数量少，差异应谨慎解释。')
    s+=head('用两个检测器重新检测解码图')
    s+=table(['方法','MSHNet IoU','DNANet IoU','DNANet Pd','DNANet Fa','匹配目标数'],
       [[short(k),number(d[k,'msh']['iou']),number(a['iou']),number(a['pd3']),number(a['fa3']),a['matched']]for k in labels for a in [d[k,'dna']]],'tight',[0,6])
    s+=note('IoU 与 Pd 用百分数。Pd 以质心距离小于 3 像素做匹配。Fa 为每百万像素的未匹配预测面积。MSHNet 同时用于定位，DNANet 在这里仅用于复测，两者不能代替外部测试。')
    s+=callout('只改背景量化的 Slim 已出现漏检损失。加误差块后，全量目标质量提升，但预测核心以外的目标缺少直接补偿。下一次比较应同时报告漏检、全图与单图长度。')
    return page('小目标增益和漏检代价需要分开看','分组与检测　/　同一批重建图',s)

def modulo(root):
    doc,get=db(root)
    if not doc.get('fold'):return None
    s=lead('与残差块相同，每个预测域给 2 字节地址和 3 字节数据。编码器按预测掩码与原图纹理定位，只写亮度的余数，无需在编码端先合成全图。')
    s+=head('同一主层下逐张等长')
    labels=['Three','Block','Center','Fold','Aligned','BudgetBlock','BudgetCenter','BudgetFold']
    s+=table(['方案','字节变化','目标 dB','相对 A','95% 区间','背景变化','小目标变化'],
                [[short(k),percent(r['rate_pct'],3),number(r['target']),delta(r['target_gain']),ci(r,d=2),delta(r['bg_gain']),delta(r['small_gain'])]for k in labels for r in [get(k)]],'tight',[1,3,5,7])
    s+=head('同一段比特，用两种方式解码')
    s+=para('每个域取紧凑网格的 12 个点，将原始亮度四舍五入后整除 4，再写入最低两位。因此亮度间隔为 4，周期为 16。主层已有的重建亮度可辅助判断落在哪个周期。最近中心法直接选距离最近的亮度区间中心。取模法用四个正弦项拟合校正量，降低跨周期误修正的风险。')
    s+=para('在训练集前 500 张上拟合、后 163 张上选参数，然后在全部 663 张上重拟合四个系数。解码只读取主层重建和当前文件内的记录。测试时没有对不同间隔逐图竞选。')
    s+=table(['配对比较','全量目标差','95% 区间','后 632 张目标差'],
            [[short(k)+' 相对 '+short(b),delta(get(k,b)['target_gain']),ci(get(k,b),d=3),delta(get(k,b,'remaining')['target_gain'])] for k,b in [('Fold','Center'),('Fold','Block'),('BudgetFold','BudgetCenter'),('BudgetFold','BudgetBlock')]],'tight')
    s+=note('所有质量均为 dB。单独核对了每张的两种取模解码共用相同字节、两种主层共用相同的余数，且校正范围之外的像素保持不变。编码时节省一次图像合成，实际耗时还受检测、封装和主码流熵编码影响。')
    return page('能否省去编码端额外的图像合成','原图亮度取模　/　固定参数',s)

def per_image(root):
    from report import rows
    from math import log10
    import numpy as np
    data=rows(source(root)/'details.csv')
    lookup={(a['name'],a['label']):a for a in data}
    labels=['A','Slim','Block','BudgetBlock']
    measurements=[]
    for name,k in lookup:
        if k!='A':continue
        a,slim,block,end=[lookup[name,g]for g in labels]
        gain=lambda q:10*log10(float(a['target_sse'])/float(q['target_sse']))
        measurements.append((int(end['bytes'])-int(a['bytes']),gain(end),name,gain(slim),gain(block),int(end['target_px']),int(a['miss_count'])))
    assert len(measurements)==664 and sum(v[1]<0 for v in measurements)==5
    values=np.array([v[:2]for v in measurements])
    q=np.percentile(values,[5,50,95],axis=0)
    axis=lambda t:53+6.58*(t+70)
    up=lambda d:24+14*(18-d)
    svg=['<svg viewBox="0 0 710 338" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="每张图相对 A 的额外字节与目标 PSNR 变化">']
    svg.append('<text x="5" y="14" fill="#244358" font-size="12">目标增益（dB）</text>')
    for t in (0,4,8,12,16):
        y=up(t);color='#647c8a'if t==0 else '#deeaec'
        svg.append(f'<path d="M53 {y}H678" stroke="{color}"/><text x="43" y="{y+4}" text-anchor="end" font-size="11" fill="#40596a">{t}</text>')
    for t in (-70,-60,-50,-40,-30,-20,-10,0,10,20):
        x=axis(t);color='#7a9099'if t==0 else '#e5eeef'
        svg.append(f'<path d="M{x:.1f} 24V300" stroke="{color}"/><text x="{x:.1f}" y="313" text-anchor="middle" font-size="11" fill="#40596a">{t}</text>')
    for cost,v,name,*_ in sorted(measurements,key=lambda r:-r[1]):
        color='#b33e1a'if v<0 else '#087a70'
        r=4 if v<0 else 2.7
        opacity=1 if v<0 else .49
        svg.append(f'<circle cx="{axis(cost):.2f}" cy="{up(v):.2f}" r="{r}" fill="{color}" fill-opacity="{opacity}"><title>{name}　{cost:+} 字节　{v:+.3f} dB</title></circle>')
    svg.append('<text x="682" y="333" text-anchor="end" fill="#244358" font-size="12">单图额外字节（相对 A）</text></svg>')
    s=lead('每个点代表一张图。右侧文件变长，上方目标质量改善。橙色为误差增加的 5 张，其余为绿色。图中纵坐标以单图目标的均方误差计算。')
    s+=''.join(svg)
    s+=note(f'文件长度变化的第 5、50、95 百分位分别为 {q[0,0]:+.0f}、{q[1,0]:+.0f}、{q[2,0]:+.0f} 字节。单图目标增益中位数为 {q[1,1]:.3f} dB，与按全部目标像素汇总的 1.910 dB 口径不同。')
    s+=head('逐一复查出现退化的图像')
    s+=table(['图像','目标像素','漏检数','额外字节','仅调背景','仅误差块','背景 + 误差块'],
       [[name,num,miss,f'{cost:+}',delta(slim),delta(block),delta(v)] for cost,v,name,slim,block,num,miss in sorted(measurements,key=lambda r:r[1])[:5]],'tight')
    s+=note('后三列均为相对原版 A 的目标 PSNR 差值，单位 dB。漏检数按预测核心与 GT 的交集判定。这五张依据结果选出，仅用于定位误差来源。')
    return page('平均码率相近，单张图会多用多少字节','单图代价　/　背景量化 + 误差块',s)

def fast_direct(root):
    base=root/'tables'
    packs={k:base/k/'vs_a_splits.json'for k in ('simple664','five664')}
    if not any(p.exists()for p in packs.values()):return None
    doc,get=db(root)
    values={}
    for key,p in packs.items():
        if p.exists():
            for item in read(p):
                if item['label']=='A':
                    a=get('A','A',item['scope'])
                    assert item['bytes']==a['bytes'] and abs(item['target']-a['target'])<1e-8
                values[item['label'],item['scope']]=item
    keys=[k for k in ['Aone_Sharp','Aone_Feed','Aone_Unit','A5_gao'] if (k+'_raw','all')in values]
    body=lead('把搜索严格限制为一次修正或五次潜变量更新。参考文件、修改的起点和评分基准都来自同一份 A。编码器只看原图和预测区域。每种配置只输出一个新候选。')
    data=[]
    for k in keys:
        for kind,title in [('raw','直接发送'),('cap','限长回退')]:
            name=k+'_'+kind
            a=values[name,'all'];b=values[name,'remaining']
            data.append([short(k+'_raw'),title,percent(a['rate_pct'],3),delta(a['target_gain']),ci(a,d=2),delta(b['target_gain']),delta(a['bg_gain'])])
    body+=table(['方法','发送规则','字节差','目标差','95% 区间','后 632 张','背景差'],data,'tight',list(range(0,len(data),2)))
    body+=note('质量均相对原版 A，单位 dB。前 32 张用于探索。每个直接发送结果都计入实际长度。限长回退还需生成 A 文件，比对预测区、全图误差和真实字节数。')
    body+=head('一次修正如何产生')
    body+=para('锐化只修改预测核心处的输入。残差反馈把初次重建误差加回输入，再编码一次。单整数修正只改一个主潜变量，按梯度绝对值最大的位置确定方向。三者都沿用原版 A 的解码器。')
    body+=para('五步 Gao 在冻结 A 上进行退火舍入并调整主步长，最终只保留第 5 步。首 32 张的 5 步候选与同样参数的 100 步轨迹第 5 步逐字节核对。限长组可退回 A，直接组不按真值或长度选图。')
    body+=head('用真实字节变化判读')
    body+=table(['方法','更短','等长','更长','目标改善','目标下降','逐目标差','漏检差'],
        [[short(k+'_raw'),r['shorter'],r['same'],r['longer'],r['improved'],r['worse'],delta(r['instance_gain']),delta(r['miss_gain'])]
        for k in keys for r in [values[k+'_raw','all']]],'tight')
    body+=note('最后一表只列直接发送组。最小目标和漏检分组见工作簿。不同实际字节数对应不同工作点，不据此给出统一的 BD-rate。')
    return page('少步编码相对原版 A 的实际代价','一次或五步　/　664 张',body)

def timed(root):
    f=root/'checks/fast_summary.json'
    if not f.exists():return None
    rows=read(f);d={r['route']:r for r in rows}
    env=read(f.with_name('fast.json'))
    assert not env['allow_busy']and env['n']==32 and env['repeat']==2
    s=lead('同一张 4090 独占运行。各方法先预热，再按轮换顺序测首 32 张各两次。每次同步 GPU，实时预测目标，重新生成完整文件并解码。图片已在主存。模型加载与磁盘读写不计时。')
    labels={k:short('Aone_'+k+'_raw')for k in ['Sharp','Feed','Unit']}
    s+=table(['方法','准备与检测','编码均值','中位数','编码 P95','解码均值','总耗时','相对 A'],
      [[labels.get(k,short(k))]+[number(r[u],1)for u in ['prepare_avg','encode_avg','encode_median','encode_p95','decode_avg','total_avg']]+[number(r['relative'],2)+'×']
       for k,r in d.items()],'tight',[i for i,k in enumerate(d) if k in ('A','BudgetBlock','BudgetFold')])
    s+=note('时间均为毫秒。准备与检测已计入编码均值。相对 A 用两端时间之和。单整数修正有一次反向传播，其余表内方法无需梯度。时间和 664 张精度分开测量。')
    s+=head('哪些计算可以省去')
    a,b=d['BudgetBlock'],d['BudgetFold']
    s+=para(f"误差块须在编码端调用一次合成网络，以得到残差。取模只读取原图亮度。加入相同背景量化后，取模相对误差块的平均编码时间变化为 {percent(100*(b['encode_avg']/a['encode_avg']-1),1)}，解码端时间变化为 {percent(100*(b['decode_avg']/a['decode_avg']-1),1)}。")
    s+=callout('以上时间包含 MSHNet。历史 3090 的整数搜索计时提前准备了检测结果，还使用不同硬件。两批绝对耗时不能直接用来计算加速倍数。')
    return page('单图实际耗时包含目标预测','速度　/　同机重复实测',s)

def pages(root):
    if source(root) is None:return []
    return [v for v in (principal(root),isolate(root),subgroup(root),per_image(root),modulo(root),fast_direct(root),timed(root))if v]

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name',default='FastReport',nargs='?')
    ap.add_argument('--path',default='gpu/validated')
    a=ap.parse_args();items=pages(l.base/a.path)
    assert items
    (l.base/'checks').mkdir(exist_ok=True)
    l.export(a.name,'红外小目标重建与文件长度',items)
    l.render(a.name)
