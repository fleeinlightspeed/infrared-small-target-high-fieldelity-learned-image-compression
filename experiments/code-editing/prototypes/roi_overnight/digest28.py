"""Create a numerical companion to the written conclusions, from audited tables only."""
from pathlib import Path
import argparse
import csv
import json


def read(f):
    return json.loads(f.read_text(encoding='utf-8'))


def csvrows(f):
    with f.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def f(x,precision=3):
    return (f'{float(x):+.{precision}f}').replace('-','−')


def n(x):
    return f'{int(x):,}'


def conf(row,col,lo,hi):
    return f(row[col])+' ['+f(row[lo])+', '+f(row[hi])+']'


def markdown(root,folder):
    load=lambda k:csvrows(folder/(k+'.csv'))
    text=[]
    def add(body):
        text.append(body.strip()+'\n')
    def table(labels,lines):
        s=lambda v:'| '+' | '.join(map(str,v))+' |'
        add('\n'.join([s(labels),s(['---']+['---:']*(len(labels)-1)),*[s(line) for line in lines]]))
    rounds=load('by_round')
    compare=load('paired_arms')
    signals=load('collection')
    averages=load('random_only_selection') if (folder/'random_only_selection.csv').is_file() else load('selection_pairs')
    tests=load('all_test')
    files={x['model']:x for x in load('files')}
    seed=read(root/'rl_seed.json')['seed']
    grpo=read(root/'grpo/selection.json')['best']
    final=csvrows(root/'grpo/audit_test.csv')
    v=next(r for r in final if r['model']=='Grpo' and int(r['cap'])==32)
    baseline=seed['group']
    base_psnr=float(v['baseline_db'])
    add('# 从模仿学习到 GRPO 的逐轮数字')
    add(f'以每张图实际发送的文件计分。664 张历史测试图的 FTIC-L 原始目标 PSNR 为 {base_psnr:.4f} dB，共 {n(v["baseline_bytes"])} 字节。以下实验均以最多 32 次修改运行。目标增益是总体平方误差之比转换成的 dB，不是逐图 dB 平均值。')
    add('## 主要对照')
    add(f'模仿起点按合并后 80 张验证图的分数选定，为 {baseline} 的第 {seed["epoch"]} 个 epoch，验证增益 {f(seed["score"])} dB。强化学习在更新过的权重中选出 {grpo["trial"]} 的第 {grpo["block"]} 个保存点，验证增益 {f(grpo["gain"])} dB。')
    table(['策略','目标 PSNR','目标增益','背景变化','总字节变化','回退图','改善 / 持平 / 下降','实际改动 / 图'],[
        [tag,format(base_psnr+float(r['gain_db']),'.3f'),f(r['gain_db']),f(r['bg_db'],4),
        f(r['byte_delta'],0),r['fallback'],r['improved']+' / '+r['same']+' / '+r['worse'],
        format(float(r['mean_steps']),'.2f')] for tag in ['P',baseline,'GRPO'] for r in [files[tag]]])
    table(['GRPO 相对','目标差值与配对 95% 区间','改善','持平','下降','字节差值'],[
        [baseline if r['reference']=='Seed' else r['reference'],
         conf(r,'difference_db','difference_db_lo','difference_db_hi'),
         r['difference_db_wins'],r['difference_db_ties'],r['difference_db_losses'],f(r['change_bytes'],0)]
        for r in compare if r['model']=='GRPO'])
    add('每张图都单独比较试编码长度与原始 L 文件长度。试编码超长时只发送原文件，不根据目标误差筛选。字节比较的参照是原始 L，因此对另一学生的文件来说也可能变长。')
    add('## 每轮权重的测试')
    add('N 正常停止，C 决策时忽略两个停止分数并收集满 32 步，M 每轮随机延长 282 张图，W 复用 M 的同一批数据并从采集学生的动作权重开始。N、C、M 每轮重新随机初始化。所有测试恢复两个停止判断。')
    add('括号内为动作 epoch。最佳五期中间点是连续五份权重的平均验证增益最高的窗口中心，直接使用中间那一份权重。')
    score=lambda row,key:f(row[key+'_test'])+' ('+row[key+'_epoch']+')'
    table(['组','最高验证增益','验证选点测试','末期测试','最佳五期中间点测试','选点减末期与配对区间'],[
        [r['group'],f(r['best_val']),score(r,'best'),score(r,'last'),score(r,'stable'),
         conf(r,'best_vs_last','best_vs_last_lo','best_vs_last_hi')] for r in rounds])
    table(['只统计随机初始化组','平均差和区间','更好','相同','更差'],[
        [r['contrast'],conf(r,'average_db','lo','hi'),r['wins'],r['ties'],r['losses']] for r in averages])
    add('所有差值均以左侧策略减右侧策略计算。每次在 664 张图上有放回成对抽样，重复 10,000 次，各组使用同一套抽样索引。这里的区间只反映图像抽样变化，不包括重新训练的差异，也不等于另一个独立测试集。')
    table(['同轮对照','目标差与配对区间','改善 / 持平 / 下降','字节变化'],[
        [r['model']+' − '+r['reference'],conf(r,'difference_db','difference_db_lo','difference_db_hi'),
         r['difference_db_wins']+' / '+r['difference_db_ties']+' / '+r['difference_db_losses'],
         f(r['change_bytes'],0)] for r in compare if r['model']!='GRPO'])
    add('## 采集和初始化的配对比较')
    add('C、N、M 同轮的初始化相同。W 与 M 的训练状态、随机顺序和优化器设置相同。轮间沿用各自的历史采集池。下面先对每轮求差，再取各轮差值的平均。同一张图在不同轮次共用相同的抽样权重。')
    table(['保存口径','比较','轮数','测试平均差和配对区间','分轮差值'],[
        [r['setting'],r['contrast'],r['rounds'],conf(r,'mean_db','lo','hi'),' / '.join(f(s) for s in r['round_effects'].split())]
        for r in load('paired_rounds')])
    add('## 验证选点的稳定性')
    add('每次从 80 张验证图有放回抽取 80 张，重新选动作 epoch。表中频率为 10,000 次抽样中再次选回原来那一期的比例。后两列为最高点规则在抽中的图上、在该次未抽中的图上分别算出的平均增益。这里的未抽中图可能已参与前轮选点，仅用来说明选点敏感性。')
    rates={(r['group'],r['criterion']):r for r in load('checkpoint_sensitivity')}
    table(['组','最高点选回率','五期中心选回率','抽中图平均','未抽中图平均'],[
        [t,format(float(a['kept_fraction']),'.1%'),format(float(b['kept_fraction']),'.1%'),f(a['mean_inbag_db']),f(a['mean_oob_db'])]
        for t in [r['group'] for r in rounds] for a,b in [(rates[t,'best'],rates[t,'stable'])]])
    add('## 每轮有多少数据')
    add('每个动作 epoch 有 10,844 条完整示范中的决策样本加 2,711 条带 G32 反馈的学生状态，学生占 20%。每一轮做 30 个动作 epoch。独立停止训练另计。自然停止后的状态指 t 严格大于该轨迹原本会停止的步数。后期指决策时已改过至少 16 次。')
    table(['分组','可抽状态数','当轮选取','偏离示范','自然停止后','累计池','每期后期样本','优化步数'],[
        [r['group'],n(r['states']),('复用 '+r['corpus']) if r['group'][0]=='W' else n(r['labels']),
         n(r['off_demo']),n(r['after_stop']),n(r['total_pool']),format(float(r['mean_late_trained']),'.1f'),
         n(r['updates'])] for r in signals])
    add('## GRPO 训练')
    training=load('training_grpo')
    labels=sorted(set(v['trial'] for v in training))
    cfg={t:read(root/'grpo'/t/'config.json') for t in labels}
    steps={t:[v for v in training if v['trial']==t] for t in labels}
    table(['试验','起点','更新模块','保存数','采样批数','策略优化遍数 / 批','轨迹数','实际改动次数','验证峰值','最后验证'],[
        [t,cfg[t]['start'],cfg[t]['options']['tune'],len(steps[t]),n(sum(int(y['updates']) for y in steps[t])),
         cfg[t]['options']['passes'],n(sum(int(y['paths']) for y in steps[t])),
         n(sum(int(y['edits']) for y in steps[t])),f(max(float(y['validation_db']) for y in steps[t])),
         f(steps[t][-1]['validation_db'])] for t in labels])
    for t in labels:
        opt=cfg[t]['options']
        rew=cfg[t]['reward']
        temp=str(opt['temperature'])
        if opt.get('end_temperature'):
            temp+=f" 在前 {opt['anneal_steps']} 次修改中线性变化至 {opt['end_temperature']}"
        add(f'**{t}** 每批最多 {opt["images"]} 张图，每图 {opt["group"]} 条轨迹，动作温度 {temp}，停止温度 {opt["stop_temperature"]}。动作和额外停止头的配置学习率分别为 {opt["actor_lr"]}、{opt["head_lr"]}，只更新表中指定模块。过程优势占 {rew["process"]:.0%}，折扣 {rew["discount"]}。质量形式 {rew["quality"]}，真值目标占 {rew["gt"]:.0%}，背景容忍 {rew["allowance"]} dB，超出部分系数 {rew["background"]}。比特项系数 {rew["rate"]}，节码奖励上限按 {rew["reserve"]} 比特计。单步成本 {rew["edit"]}，终点每超 1 字节惩罚 {rew["oversize"]}，最多计 4 字节。')
    add('整条轨迹的真实文件长度用于终点反馈。过程反馈用每次真实合成后的误差变化和估计比特变化。没有 KL 约束。详细定义见 METHOD.md。')
    table(['冻结后复测','上限','测试增益','对 P 的变化与配对区间','总字节变化','回退'],[
        [r['model'],r['cap'],f(r['gain_db']),conf(r,'change_vs_P','paired_lo','paired_hi'),
         f(r['byte_delta'],0),r['fallback']] for r in final])
    add('Imit 是强化学习之前的种子，Grpo 为在强化学习验证结果中选出的权重。若出现 End，则是该试验不同于入选权重的末期版本。')
    if (folder/'encoding_time.csv').exists():
        times=load('encoding_time')
        env=times[0]
        add('## 编码耗时')
        add(f'在 {env["device"]} 上，对 80 张验证图逐张编码。预热 5 张，按图随机排列四种编码方式，每张重复 {env["repeats"]} 次，先对同一张图取中位数，再跨图统计。包含生成原文件、策略计算和必要的试编码。输入已读入内存，未计上游检测和解码。采样时观察到的其他 GPU 计算进程最多 {env["max_other_processes"]} 个。这里是当前实现的实测耗时。')
        table(['策略','均值 / ms','中位数 / ms','第 90 百分位 / ms','均值比 L','平均多用 / ms'],[
             [v['model'],*[format(float(v[k]),'.2f') for k in ('mean_ms','median_ms','p90_ms','ratio_mean','mean_extra_ms')]] for v in times])
    if (folder/'modules.csv').exists():
        add('## 交叉替换验证')
        add('在选点冻结之后，固定动作网络和附加停止头中的一个，只替换另一个，重新编码 80 张验证图。基础动作网络含原本的停止判断。额外停止头还会读取动作分布，所以固定停止头权重也会改变实际停止步数。这是对已训练参数的诊断。')
        names={'seed':'原始种子','base_changed':'只替换基础动作网络','head_changed':'只替换额外停止头','updated':'两部分用 GRPO 权重'}
        table(['权重组合','验证增益','相对种子与区间','改变停止时刻的图','平均尝试步数','回退'],[
            [names[v['combination']],f(v['gain_db']),conf(v,'vs_seed_db','vs_seed_db_lo','vs_seed_db_hi'),v['changed_lengths'],format(float(v['attempts']),'.2f'),v['fallback']] for v in load('modules')])
    if (folder/'stop_offsets.csv').exists():
        add('## 后期动作与停止诊断')
        add('根据验证时记录的最终整数状态，在 CPU 上重算两个停止分数。仅额外头表示基础动作网络在那个状态仍会继续。')
        table(['策略','仅基础头','仅额外头','二者同时','上限或空掩码','数值不匹配'],[
             [v['model'],v['base'],v['learned'],v['both'],int(v['limit'])+int(v['empty']),v['mismatch']] for v in load('validation_stop_source')])
        late=load('same_start')
        offsets=load('stop_offsets')
        add('以下两个表都只使用 80 张验证图。第一张表先让 P 生成指定数目的共同前缀，再由每个策略强制继续 4 步。数值是相对该前缀的额外增益。此处忽略停止并跳过码长保护。')
        tags=list(dict.fromkeys(r['model'] for r in late))
        table(['策略','已改 4 次','已改 8 次','已改 16 次','已改 24 次'],[
           [t,*[f(next(r['increment_db'] for r in late if r['model']==t and int(r['prefix'])==k)) for k in [4,8,16,24]]] for t in tags])
        add('第二张表使用各自的整条路径和自身停止位置，分别固定提前或延后 4 步，限制在 0 至 32 步。各自试编码，超长回退。最后一列的正值表示延后停止更好。部署时不会比较这三份结果。')
        by={(r['model'],int(r['offset'])):r for r in offsets}
        table(['策略','提前 4 步','正常','延后 4 步','延后减正常与配对区间'],[
            [t,*[f(by[t,k]['gain_db']) for k in [-4,0,4]],conf(by[t,4],'vs_stop_db','vs_stop_db_lo','vs_stop_db_hi')] for t in tags])
    out=folder/'numbers.md'
    out.write_text('\n'.join(text),encoding='utf-8')
    print('NUMBERS',out,len(rounds),len(training),len(tests))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('evidence',type=Path)
    ap.add_argument('folder',type=Path)
    a=ap.parse_args()
    markdown(a.evidence,a.folder)
