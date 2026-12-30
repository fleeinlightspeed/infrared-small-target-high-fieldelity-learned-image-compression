"""Static comparison of count distributions, quality, time and verification failures."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
import numpy as np


GROUPS = [
    ('原始策略和同码流版本', [
        ('S24','S24 原版'),('S24_prune','S24 省略无效重建'),
        ('R2','R2 原版'),('R2_prune','R2 省略无效重建'),
        ('R4','R4 原版'),('R4_prune','R4 省略无效重建')]),
    ('预测轮间变化', [
        ('R4_joint_endpoints_13','R4 第 1、3 轮后刷新，保留终检'),
        ('R4_joint_endpoints_13_select','R4 第 1、3 轮后刷新，按风险终检'),
        ('R4_joint_endpoints_select','R4 无中途刷新，按风险终检'),
        ('R2_joint_endpoints_1_select','R2 第 1 轮后刷新，按风险终检'),
        ('S24_joint_endpoints_select','S24 按风险终检')]),
    ('按图分配预算', [
        ('Route25','Route25  ·  L 或 R2'),('Route50','Route50  ·  L、S24 或 R4'),
        ('Route75','Route75  ·  L、S24 或 R2'),('RouteAll','RouteAll  ·  每张图都启动策略')]),
    ('编码端零次合成', [
        ('R2_proxy_joint','R2 初始误差与轮间预测'),
        ('R4_latent_joint','R4 逐系数校准与轮间预测')])]


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return {r['method']:r for r in csv.DictReader(f)}


def draw(folder,out,dpi=190):
    data = read(folder/'summary.csv')
    counts = read(folder/'counts.csv')
    baseline = data['L']
    keys = [k for _,rows in GROUPS for k,_ in rows]
    assert set(keys)==set(counts)==set(data)-{'L'}
    regular = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if regular.exists():
        plt.rcParams['font.family'] = FontProperties(fname=str(regular)).get_name()
    plt.rcParams.update({'svg.fonttype':'path','axes.unicode_minus':False,'svg.hashsalt':'ftic-followup'})
    ink,soft = '#142F42','#456379'
    palette = ['#DBE4E9','#8EC8CF','#42A5A8','#1C797F','#25536E','#122D48']
    gain_colors = ['#225D79','#087167','#785990','#915534']
    risk = '#A34220'
    fig = plt.figure(figsize=(15.2,10.8),facecolor='white')
    def put(x,y,s,sz=10,c=ink,bold=False,ha='left'):
        fig.text(x,y,s,color=c,fontsize=sz,ha=ha,va='center',weight='bold' if bold else 'normal')
    def rect(x,y,w,h,c,z=0):
        fig.add_artist(Rectangle((x,y),w,h,transform=fig.transFigure,linewidth=0,facecolor=c,zorder=z))
    def line(x0,x1,y,c='#DAE5EB'):
        fig.add_artist(plt.Line2D([x0,x1],[y,y],transform=fig.transFigure,color=c,linewidth=.65))
    put(.041,.949,'FTIC-L 编码端重建次数与小目标质量',21,ink,True)
    put(.041,.903,f"NUDT-SIRST   /   {baseline['n']} 张图   ·   256 × 256   ·   RTX 4090   ·   目标 PSNR 基线 {float(baseline['target_dB']):.3f} dB   ·   每张图的最终文件均不超过对应 L 的字节数",11,soft)
    put(.041,.851,'推理方案',11,ink,True)
    put(.254,.851,'各重建次数的图像占比',11,ink,True)
    for j,color in enumerate(palette):
        x = .254+.0307*j
        rect(x,.816,.0104,.0146,color)
        put(x+.013,.8234,str(j),9,soft)
    put(.486,.851,'次 / 图',11,ink,True,'right')
    put(.520,.851,'目标 PSNR 增益 / dB',11,ink,True)
    put(.800,.851,'编码耗时',11,ink,True,'right')
    put(.800,.823,'毫秒 / 图',9,soft,False,'right')
    put(.880,.851,'退化',11,ink,True,'right')
    put(.880,.823,'图数',9,soft,False,'right')
    put(.955,.851,'超限',11,ink,True,'right')
    put(.955,.823,'图数',9,soft,False,'right')
    line(.041,.959,.801)
    gmax = max(6,int(np.ceil(max(float(data[k]['hi95']) for k in keys))))
    scale = .158/gmax
    for tick in range(0,gmax+1,2):
        put(.520+tick*scale,.823,str(tick),9,soft,False,'center')
    y = .780
    step = .0312
    for j,(title,items) in enumerate(GROUPS):
        color = gain_colors[j]
        rect(.041,y-.012,.918,.024,'#EFF4F6')
        put(.048,y+.0002,title,9.6,color,True)
        y -= step
        for key,label in items:
            r = data[key]
            n = int(r['n'])
            put(.048,y,label,9.8,ink)
            x = .254
            assert sum(int(counts[key]['calls_'+str(i)]) for i in range(6))==n
            for i,fill in enumerate(palette):
                w = .178*int(counts[key]['calls_'+str(i)])/n
                if w>0:
                    rect(x,y-.0068,w,.0136,fill)
                x += w
            put(.486,y,f"{float(r['mean_gs']):.2f}",10,ink,True,'right')
            low,v,high = [float(r[k]) for k in ('lo95','gain_dB','hi95')]
            for tick in range(0,gmax+1,2):
                rect(.520+tick*scale,y-.015,.0005,.030,'#DFE9EC')
            fig.add_artist(plt.Line2D([.520+low*scale,.520+high*scale],[y,y],
                           transform=fig.transFigure,color=color,linewidth=1.7))
            fig.add_artist(plt.Line2D([.520+v*scale],[y],transform=fig.transFigure,
                           linestyle='none',marker='o',markersize=5.8,
                           markerfacecolor=color,markeredgewidth=0))
            put(.734,y,f'{v:+.3f}',10,color,True,'right')
            put(.800,y,f"{float(r['mean_ms']):.1f}",9.8,ink,False,'right')
            put(.880,y,r['worse'],9.8,ink,False,'right')
            violations = int(r['full_limit_violations'])
            put(.955,y,str(violations),9.8,risk if violations else ink,bool(violations),'right')
            y -= step
    line(.041,.959,y+.011)
    put(.041,.095,'颜色条从左至右为编码时调用像素合成网络 0 至 5 次的图像占比。增益按全部真值目标像素汇总，横线为按图配对抽样 5,000 次的 95% 区间。',9.5,soft)
    put(.041,.066,'退化指单图目标平方误差高于 L。超限指单图全图亮度平方误差超过 L 的 1.01 倍。按风险终检时，估计值不能保证每张图都通过质量检查。',9.5,soft)
    put(.041,.037,'Route25、50、75 允许对部分图像直接发送 L。计时包含误差估计和完整编码，使用缓存的检测掩码，不含图像读取、预热和事后解码。',9.5,soft)
    fig.savefig(out.with_suffix('.png'),dpi=dpi)
    fig.savefig(out.with_suffix('.svg'),metadata={'Date':None})
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--dpi',type=int,default=190)
    a = p.parse_args()
    draw(a.folder,a.out,a.dpi)
