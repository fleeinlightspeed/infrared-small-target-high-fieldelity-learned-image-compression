"""Generate the portable comparison viewer without external resources or JavaScript."""
from pathlib import Path
from html import escape
import csv

P=Path(__file__).resolve().parent
def read(name):
    with (P/'tables'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
rows={(r['split'],r['before'],r['after']):r for r in read('contrasts')}
zs={(r['span'],r['before'],r['after']):r for r in read('z_contrasts')}
zm={(r['span'],r['method']):r for r in read('z_scores')}
pages=[
 ('动作与观测','好动作已经在候选里，为什么还会选错？',
  '一次修改会改变其余动作的价值。动态评分跟着预算和残差变化，真实观测帮助校正估计。下面每一行使用同一批 664 张图，比较两种设置。',[
 ('test664','R4_roi_zero_scaled','R4_roi_one_joint','初始残差从预测换成实测','当前 R4 · 后续都用 Delta','后续变化预测器相同。真实初始信息也会改变候选和停点，这一项衡量获得该观测后的整体效果。'),
 ('test664','Static24','S24','静态评分换成动态评分','历史 24 步 · 分别训练','静态版把动作和停止的动态斜率同时固定为零。三个种子的开发对照也支持动态打分。'),
 ('test664','S32','R4','同为 32 步，从一轮改为四轮','历史学生 · 权重相同','四轮重看状态、重选候选并改变每轮预算和停点。无法只归因于重建。'),
 ('test664','S24','S32','单轮从 24 步延至 32 步','历史学生 · 权重相同','579 张图误差完全相同。预算增加时，策略仍可以提前停止。'),
 ('test664','R4_roi_one','R4_roi_two','第二轮后补一次真实观测','当前 R4 · 模板更新','相同学生和模板，平均观测次数从 1 增至 1.99。最终目标增益为 +4.872 dB。'),
 ('test664','R4_roi_one','R4_roi_one_joint','用 Delta 替代模板','当前 R4 · 初始实测一次','这里比较两个更新方法。增益区间跨零，暂时无需把额外模型列为必需项。'),
 ('test664','R4_roi_four','R4_roi_ref','四轮都测后，末尾再测一次','当前 R4 · 附加验收','大部分输出不变。保留实际文件长度检查，去掉最后的像素验收值得优先考虑。')]),
 ('训练步骤','哪些训练阶段值得保留？',
  '沿旧学生的训练顺序看。教师初始化后做蒸馏，然后从同一蒸馏权重出发，比较两种过程奖励。原 R4 的训练链里没有 DAgger 和新 Z 学生。',[
 ('test664','Rule24','S24','完整学生与解析规则相差多少','历史 24 步 · 相同上游输入','规则也动态更新候选收益。完整学生多出的部分合并了教师初始化、蒸馏和学生阶段过程 GRPO。'),
 ('test664','Init24','Distill24','教师初始化后蒸馏','历史 24 步 · 第 11 轮','教师对自己的轨迹和学生采样路径提供标签。学习的同时包括动作与停止。'),
 ('test664','Distill24','S24','蒸馏后接线性化过程 GRPO','历史 24 步 · 第 7 轮','汇总增益明确，改善图数未过半。按 L 目标总误差排序后，误差较大的那半数图片贡献了 87.2% 的净误差下降。'),
 ('test664','Distill24','Log24','蒸馏后接对数奖励 GRPO','历史 24 步 · 第 2 轮','从同一蒸馏权重出发，分支各自选轮。没有观察到可靠的额外增益。'),
 ('test664','C32','Teacher4','从通道校准换成空间校准','旧逐步教师 · 四轮','保留教师和候选构造方式，换响应估计器。实现与输入改变后，后续路径也会改变。'),
 ('test664','Teacher4','R4','逐步教师换成动态学生','四轮 · 空间校准相同','学生把前向次数降到每轮一次，端到端计时两者约 298 毫秒，单凭前向次数不能断言总时延明显缩短。'),
 ('test664','G32_bc','G32','早期 G32 过程 GRPO','旧教师 · 两个入选检查点','模仿学习入选第 7 轮，训练流程在第 18 轮后衔接 GRPO。另有 80 张开发图以第 18 轮为起点，三个种子分别增加 0.472、0.572、0.542 dB。')]),
 ('其他分支','哪些结果不能算到 R4 头上？',
  '开发数据和历史测试数据分别标注。零次分块 GRPO 的三个完成组在 64 张上均未超过冻结起点。DAgger 的可确认收益集中在提前停止。',[
 ('dev64','R_32','P_32','DAgger 学生只加提前停止','64 张 · 冻结 R 的动作权重','R 保留的修改可能过多。P 只学习什么时候截断，不能将收益全部归给 DAgger。'),
 ('dev64','A_32','M_32','首批纠偏数据占 20%','64 张 · 通道卷积学生','与纯离线学生 A 相比几乎没有变化。这一个配比不能代表所有在线模仿学习。'),
 ('test664','P_32','R05_32','继续抽取 30% 访问状态重标','664 张 · 选中第 5 轮','动作和停止头重新训练，开发图收益没有在历史测试上超过 P。'),
 ('test664','P_32','N02_Best_32','随机重训和固定 20% 纠偏配比','664 张 · N02','验证选中的 N02 没有超过原 P，不支持继续增加同类轮次。'),
 ('dev64','ZZ','ZO','只给打分与停止真实初始观测','64 张 · 零次 R4 机制诊断','首步 63/64 张图中，依靠实测信息选中的动作已在零次候选池里。两个分支却只在 25 张图上选得一样。'),
 ('dev64','ZZ','OZ','只给候选生成真实初始观测','64 张 · 零次 R4 机制诊断','这里的 Z 表示估计残差。候选和打分的交叉对照提示应当优先改善打分输入。')]),
 ('Z 单步诊断','把搜索换成网络，哪一步有证据？',
  '这里只有 8 张开发图。每步都从 Z 走到的父状态独立出发。单位是 Z 目标的下降量，不能换算为 dB 或连续运行结果。',[
 ('all','copy_Z','CE','在学生的候选池内重新评出最优标签','1～16 步 · 128 个状态','原 Z 在 24 个候选中搜索。新标签来自学生实际可选的 144 个带符号动作及本轮不改。'),
 ('all','CE','dense','增加全候选收益监督','1～16 步 · 128 个状态','排序相关性变高，没有换来可辨别的实际单步增益。'),
 ('all','CE','hard','加入困难负样本','1～16 步 · 128 个状态','点估计提高，区间跨零。后半程仍有 43/64 个动作有害。'),
 ('9-16','hard','true_residual_B','诊断时把真实残差给打分','9～16 步 · 冻结学生','保持响应预测不变，后半程有害动作从 43 降至 14。真实残差在部署时有观测成本。'),
 ('9-16','hard','swap_S','直接换入冻结的 SplitProxy','9～16 步 · 同一学生','固定原候选表，只替换初始残差估计。未超过原 GainProxy 的点估计。'),
 ('9-16','frozen_F','joint_J','联合更新学生与 SplitProxy','9～16 步 · 两组都从头训练','两组后半程各有 43 次有害选择。去掉一张影响最大的图，差值变为 −0.31。训练已经完成，默认部署权重未变。')])]

def number(v,z=False):
    return (f'{float(v):+.2f}' if z else f'{float(v):+.3f}').replace('-','−')
def item(q,i):
    split,a,b,title,hint,qual=q
    isz=split in {'all','9-16'}
    if isz:
        r=zs[split,a,b]
        pre,post=[zm[split,k]['mean_gain'] for k in (a,b)]
        delta=r['delta']
        n=8
        w,l,t=[int(r[k+'_images']) for k in ('better','worse','tied')]
    else:
        r=rows[split,a,b]
        pre,post,delta=r['gain_before'],r['gain_after'],r['delta_dB']
        n={'test664':664,'dev64':64}[split]
        w,l,t=[int(r[k]) for k in ('better','worse','tied')]
    assert w+l+t==n
    unit='' if isz else ' dB'
    v=[number(x,isz) for x in [pre,post,delta,r['lo'],r['hi']]]
    color='ok' if float(r['lo'])>0 else 'maybe'
    return f"""<details {'open' if i==0 else ''}>
    <summary><span><b>{escape(title)}</b><small>{escape(hint)}</small></span>
    <strong class="{color}">{v[2]}{unit}</strong></summary>
    <div class="data"><div><small>{'平均单步收益' if isz else '相对 L 的目标增益'}</small>
    <b>{v[0]} → {v[1]}{unit}</b></div>
    <div><small>配对差的 95% 区间</small><b>[{v[3]}, {v[4]}]</b></div>
    <div><small>共 {n} 张图</small><div class="track"><i style="width:{100*w/n:.4f}%"></i><i style="width:{100*t/n:.4f}%"></i><i style="width:{100*l/n:.4f}%"></i></div>
    <em>{w} 改善　{t} 持平　{l} 变差</em></div></div>
    <p class="why">{escape(qual)}</p><code>{escape(a)} → {escape(b)}</code></details>"""

style="""
*{box-sizing:border-box}
body{margin:0;background:#f2f6f7;color:#13344a;font-family:system-ui,"Microsoft YaHei",sans-serif;line-height:1.65;font-variant-numeric:tabular-nums}
main{max-width:970px;padding:40px 24px;margin:auto}
header p{margin:2px 0 21px;max-width:780px}
header small{color:#00766b;letter-spacing:.04em;font-weight:650}
h1{font-size:clamp(24px,4.5vw,36px);letter-spacing:-.02em;margin:10px 0}
h2{font-size:21px;margin:24px 0 0}
p,footer{color:#486375}p{margin:7px 0 18px}
small{display:block;font-size:13px;color:#597183}
nav{display:flex;gap:5px;background:#dae7eb;padding:5px;border-radius:12px}
label{flex:1;text-align:center;cursor:pointer;display:block;border-radius:9px;color:#2b5265;font-weight:600;padding:9px 2px}
input{position:absolute;width:1px;height:1px;clip-path:inset(100%)}
section{display:none}
details{background:white;border:1px solid #d7e3e7;border-radius:11px;margin:10px 0;overflow:hidden}
summary{display:flex;align-items:center;cursor:pointer;gap:16px;list-style:none;padding:16px 20px}
summary::-webkit-details-marker{display:none}
summary:hover{background:#f8fcfc}
summary:after{content:'＋';font-size:19px;color:#5a7180}
details[open] summary:after{content:'−'}
summary>span{flex:1}
summary strong{font-size:19px;white-space:nowrap}
.ok{color:#007565}.maybe{color:#8b562e}
.data{display:grid;grid-template-columns:1fr 1fr 1fr;gap:10px;background:#f1f7f8;padding:14px 20px}
.data small{margin-bottom:4px}
.why{margin:13px 20px 0}
em{font-style:normal;font-size:12px;color:#244c61}
.track{display:flex;overflow:hidden;height:8px;border-radius:6px;margin-top:6px}
i{background:#00796b}i+i{background:#cedbdf}i+i+i{background:#cd744e}
code{display:block;font-size:12px;color:#587482;padding:9px 20px 14px;overflow-wrap:anywhere}
footer{font-size:13px;line-height:1.8;margin-top:24px;border-top:1px solid #cfdde2;padding-top:13px}
@media(max-width:645px){main{padding:20px 12px}nav{display:grid;grid-template-columns:1fr 1fr}label{font-size:14px}
summary{gap:8px;padding:13px}summary strong{font-size:15px}summary b{font-size:15px}.data{grid-template-columns:1fr;padding:12px}
.why{font-size:14px;margin:12px 14px 0}code{padding-left:14px}small{font-size:12px}}
@media print{main{padding:0}nav{display:none}section{display:block!important}details{break-inside:avoid}summary:after{display:none}}
"""
for i in range(len(pages)):
    style+=f'#q{i}:checked ~ #p{i}{{display:block}} #q{i}:checked ~ nav [for=q{i}]{{background:#123c51;color:white}} #q{i}:focus-visible ~ nav [for=q{i}]{{outline:3px solid #029a8e}}'
parts=['''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FTIC-L · 哪些改动带来了提升</title><style>''',style,'''</style></head><body><main><header>
<small>FTIC-L　/　NUDT-SIRST　/　12 月 26 日晚至 28 日</small>
<h1>哪些改动带来了提升？</h1>
<p>优先保留可靠残差、动态打分和必要的中途观测。当前 R4 在开始和第二轮后各测一次，平均 1.99 次，目标增益 +4.872 dB。原模型无需 DAgger 或 Z 学生权重。</p></header>''']
for i,(tab,*_) in enumerate(pages):
    parts.append(f'<input name="view" type="radio" id="q{i}" aria-label="{tab}" {"checked" if i==0 else ""}>')
parts.append('<nav aria-label="对照类别">'+''.join(f'<label for="q{i}">{tab}</label>' for i,(tab,*_) in enumerate(pages))+'</nav>')
for i,(tab,title,intro,qs) in enumerate(pages):
    parts.append(f'<section id="p{i}"><h2>{escape(title)}</h2><p>{escape(intro)}</p>'+''.join(item(q,j) for j,q in enumerate(qs))+'</section>')
parts.append('''<footer>点开任一行可查看对照、区间和逐图结果。<b class="ok">绿色</b>表示区间下界高于零，<b class="maybe">棕色</b>表示区间包含零。差值按未舍入的数字计算，跨行不可直接累加。<br>
历史原策略保留全图 1% 门槛，当前重建消融去掉该门槛。主指标按全部真值目标像素合并计算，交付文件逐图不长于 L。每个区间按图配对重采样 10,000 次，未包含重训波动。开发图曾多次使用。旧训练部分源码与原摘要不同，详细记录见复盘正文。</footer></main></body></html>''')
(P/'index.html').write_text(''.join(parts),encoding='utf8')
print(len(pages),'sections,',sum(len(a[-1]) for a in pages),'expandable comparisons.')

