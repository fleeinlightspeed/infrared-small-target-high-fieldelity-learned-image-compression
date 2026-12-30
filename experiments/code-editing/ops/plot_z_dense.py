"""Render a static summary from the paired comparison and audited decisions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


def draw(root):
    summary = json.loads((root / 'eval/summary.json').read_text())['hold']['all']
    checks = json.loads((root / 'audit/audit.json').read_text())
    audit = checks['losses']['all']
    changes = checks['changes']
    gap = -changes['worst_two_delta']
    share = changes['worst_two_delta'] / changes['negative_delta']
    with (root / 'audit/changed.csv').open(encoding='utf-8-sig') as f:
        worst = list(csv.DictReader(f))[:2]
    base = '/usr/share/fonts/opentype/noto/NotoSansCJK-'
    regular = FontProperties(fname=base+'Regular.ttc')
    bold = FontProperties(fname=base+'Bold.ttc')
    navy, muted, line = '#162F46', '#476078', '#D8E3E9'
    amber, steel = '#B54C25', '#3A6687'
    cname = ('ce', 'dense')
    fig = plt.figure(figsize=(12.5, 6.55), facecolor='white')
    def label(x,y,s,size=11,color=navy,weight=False,**opts):
        fig.text(x,y,s,fontsize=size,color=color,fontproperties=bold if weight else regular,**opts)
    def rect(x,y,w,h,c):
        fig.add_artist(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',transform=fig.transFigure))
    label(.055,.903,f"有害修改减少了 {summary['ce_harm']-summary['dense_harm']} 次，但两次高代价撤销抵消了改善",19,weight=True)
    label(.055,.844,'8 张留出图，128 个固定 Z 状态。箭头左侧为同池最优动作分类，右侧为加入全部 144 个候选收益监督后的结果。',10.7,muted)
    rect(.055,.663,.89,.137,'#F1F6F8')
    for x,desc,key,fmt in [(.075,'候选收益秩相关','rho','.3f'),(.295,'最优动作命中次数','opt','d'),
                           (.52,'有害修改次数','harm','d'),(.735,'平均单步收益','gain','+.2f')]:
        label(x,.749,desc,10.5,muted)
        a,b=(format(summary[k+'_'+key],fmt) for k in cname)
        label(x,.69,a+'   →   '+b,14,weight=True)
    label(.055,.576,'负收益的绝对值合计',13,weight=True)
    label(.563,.576,'退步最大的两次决策',13,weight=True)
    assert audit['ce']['undo'] == audit['dense']['undo']
    assert all(r['dense_bad_undo']=='1' and r['ce_bad_undo']=='0' for r in worst)
    label(.055,.52,f"两版均有 {audit['ce']['undo']} 次错误撤销，代价却不同。",10.5,muted)
    label(.563,.52,f'新增的两次错误撤销使收益合计下降 {gap:.2f}。',10.5,muted)
    for i, (key,name) in enumerate(zip(cname,['同池分类','增加监督'])):
        y=.395-i*.132
        data=audit[key]
        label(.055,y+.018,name,10.6)
        x=.13
        for part,col in [('undo_loss',amber),('other_loss',steel)]:
            width=data[part]/1550*.3
            rect(x,y,width,.067,col)
            label(x+width/2,y+.02,f"{data[part]:,.1f}",10.3,'white',True,ha='center')
            x+=width
        label(x+.008,y+.019,f"{data['total_loss']:,.1f}",10.3,weight=True)
    for x,msg,c in [(.13,'错误撤销',amber),(.269,'其他有害修改',steel)]:
        rect(x,.182,.011,.021,c)
        label(x+.017,.18,msg,10,muted)
    for x,title in zip([.563,.755,.849,.943],['图像与步数','同池分类','增加监督','变化']):
        label(x,.439,title,10,muted,ha='left' if x==.563 else 'right')
    rect(.563,.417,.38,.0018,line)
    for i,r in enumerate(worst):
        y=.355-.083*i
        label(.563,y,r['name'][:6]+'  /  第 '+r['step']+' 步',10.6)
        for x,k in zip([.755,.849,.943],['ce_gain','dense_gain','delta']):
            label(x,y,f"{float(r[k]):+.2f}",10.5,amber if k=='delta' else navy,k=='delta',ha='right')
    label(.563,.18,f"在 {changes['worse']} 次变差的决策中，这两次占总降幅的 {share:.1%}。",10,muted)
    rect(.055,.121,.89,.002,line)
    label(.055,.063,'收益是 Z 目标函数的下降量，越大越好。每步独立从教师状态出发。汇总值用于比较错误代价，不能当作连续修改后的图像质量。',10,muted)
    fig.savefig(root/'comparison.png', dpi=155)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    draw(p.parse_args().root)
