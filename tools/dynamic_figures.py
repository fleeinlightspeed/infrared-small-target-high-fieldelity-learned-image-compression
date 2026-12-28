"""Bilingual editable diagrams and charts derived from the checked experiment tables."""
import argparse
import csv
from html import escape
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from verify_overnight import RESULTS

INK = '#122c40'
BODY = '#385267'
DIM = '#52697a'
SEA = '#006f68'
BLUE = '#2859a7'
OCHRE = '#a04c16'
LINE = '#cbd8dd'
TEAL_BG = '#e7f5f1'
FRAME = '#f3f6f7'
ACCENTS = {'L':DIM, 'S24':SEA, 'R2':BLUE, 'R4':OCHRE}
FONT = 'Arial, Liberation Sans, Noto Sans CJK SC, Microsoft YaHei, sans-serif'


def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


class Figure:
    def __init__(self, width, height, title):
        self.w, self.h = width,height
        self.buf = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
                    f'width="{width}" height="{height}" role="img"><title>{escape(title)}</title>',
                    '<defs><marker id="arrow" viewBox="0 0 8 8" markerWidth="7" markerHeight="7" '
                    'refX="7" refY="4" orient="auto"><path d="M0,0 8,4 0,8 Z" fill="'+BODY+'"/></marker></defs>']
        self.rect(0,0,width,height,'white')

    def rect(self,x,y,w,h,fill,stroke='none',r=0,sw=1.5):
        self.buf.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r}" '
                        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def path(self,d,stroke=LINE,sw=2,arrow=False,dash=None):
        head = ' marker-end="url(#arrow)"' if arrow else ''
        tail = f' stroke-dasharray="{dash}"' if dash else ''
        self.buf.append(f'<path d="{d}" stroke="{stroke}" stroke-width="{sw}" fill="none" '
                        f'stroke-linejoin="round"{head}{tail}/>')

    def line(self,x1,y1,x2,y2,color=LINE,sw=2,arrow=False,dash=None):
        self.path(f'M{x1:g} {y1:g} L{x2:g} {y2:g}',color,sw,arrow,dash)

    def text(self,x,y,words,fs=22,c=INK,w=400,align='start',family=FONT):
        self.buf.append(f'<text x="{x:g}" y="{y:g}" font-family="{family}" font-weight="{w}" '
                        f'font-size="{fs}" text-anchor="{align}" fill="{c}">{escape(str(words))}</text>')

    def dot(self,x,y,r,c,outline='none',sw=1.5):
        self.buf.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{c}" '
                        f'stroke="{outline}" stroke-width="{sw}"/>')

    def marker(self,x,y,key,r=8):
        c = ACCENTS[key]
        if key == 'S24':
            self.dot(x,y,r,c,'white',2)
        elif key == 'R2':
            self.rect(x-r,y-r,2*r,2*r,c,'white',1,2)
        elif key == 'R4':
            self.buf.append(f'<path d="M{x} {y-r*1.35} l{r*1.3} {r*1.3} l{-r*1.3} {r*1.3} '
                            f'l{-r*1.3} {-r*1.3} Z" fill="{c}" stroke="white" stroke-width="2"/>')
        else:
            self.dot(x,y,r-1,'white',c,3)

    def end(self):
        svg = '\n'.join(self.buf+['</svg>'])+'\n'
        ET.fromstring(svg)
        return svg


def method(zh):
    tr = lambda cn,en: cn if zh else en
    title = tr('一次策略前向，多步潜变量修正','One policy pass for sequential latent correction')
    s = Figure(1540,802,title)
    t = s.text
    t(40,57,title,37,INK,700)
    t(1498,54,tr('S24   /   编码端','S24   /   ENCODER'),21,SEA,700,'end')
    s.line(40,85,1500,85,INK,2)
    for x,num,label in ((40,'01',tr('生成候选','Form proposals')),
                        (379,'02',tr('预测打分系数','Predict coefficients')),
                        (732,'03',tr('依次修正整数','Select integer edits')),
                        (1160,'04',tr('检查完整码流','Check the full file'))):
        t(x,131,num,22,SEA,700)
        t(x+45,131,label,25,INK,700)
    for x,w,c,border in ((40,296,FRAME,LINE),(379,310,TEAL_BG,'#92c3b7'),
                         (732,385,'#ffffff','#93b2c6'),(1160,340,FRAME,LINE)):
        s.rect(x,157,w,371,c,border,10)
    for x in (336,689,1117):
        s.line(x+4,331,x+37,331,BODY,2.6,True)

    def txt(x,y,cn,en,fs=22,color=BODY,bold=400):
        t(x,y,tr(cn,en),fs,color,bold,'middle')

    txt(188,197,'原图和预测掩码','Image and predicted mask',21,INK,700)
    # A symbolic grid, never a plotted observation.
    for j in range(4):
        for i in range(9):
            selected = (i,j) in ((2,1),(3,1),(3,2),(6,3),(7,0))
            c = (OCHRE if (i,j)==(7,0) else SEA) if selected else '#d3dfe3'
            s.rect(91+i*22,226+j*21,18,17,c,'none',2)
    txt(188,338,'固定 L 主干和超潜变量','Frozen L and hyperlatents',19)
    s.line(64,360,312,360)
    txt(188,403,'128 + 16','128 + 16',31,INK,700)
    txt(188,439,'改善预测区域  +  节省比特','ROI edits + bit savers',20)
    txt(188,482,'单个位置，整数加减 1','One integer, ±1',22,SEA,700)
    txt(534,197,'每个候选 28 维','28 inputs per proposal',22,INK,700)
    txt(534,242,'144 × 28','144 × 28',29,SEA,700)
    s.line(534,257,534,276,BODY,2,True)
    s.rect(414,285,240,64,SEA,'none',8)
    txt(534,326,'共享 MLP  ·  48 × 48','Shared MLP  ·  48 × 48',20,'white',700)
    s.line(534,357,534,377,BODY,2,True)
    txt(534,413,'动作截距 + 16 个斜率','Bias + 16 slopes per edit',21,INK,700)
    txt(534,448,'STOP 截距 + 5 个斜率','Bias + 5 slopes for STOP',20)
    txt(534,492,'每图至多计算一次','At most once per image',20,SEA,700)
    txt(924,197,'随状态更新边际失真','Update marginal distortion',22,INK,700)
    txt(924,252,'sᵢ = bᵢ + wᵢᵀ (vᵢ − vᵢ₀)','sᵢ = bᵢ + wᵢᵀ (vᵢ − vᵢ₀)',27,SEA,700)
    txt(924,291,'码率余额  ·  剩余步数','Bit balance and steps left',20)
    s.rect(763,320,286,65,FRAME,LINE,7)
    txt(906,360,'选可行动作或 STOP','Choose an edit or STOP',20,INK,700)
    s.path('M1049 351 H1090 V215 H1063',BODY,2.5,True)
    s.line(905,385,905,407,BODY,2,True)
    txt(924,445,'保留符合约束的前缀','Retain a feasible prefix',21,INK,700)
    txt(924,485,'最多 24 步，无候选试解码','Up to 24 steps, no trial decodes',20,SEA,700)
    txt(1330,197,'至多检查一个新方案','At most one new candidate',21,INK,700)
    txt(1330,251,'预测区域加权误差下降','Weighted ROI error falls',21)
    txt(1330,290,'全图误差 ≤ 原值 × 1.01','Full SSE ≤ 1.01 × baseline',20)
    s.line(1185,320,1475,320)
    txt(1330,365,'整帧字节数 ≤ 原始 L','File bytes ≤ original L',22,INK,700)
    s.line(1330,387,1330,412,BODY,2,True)
    s.rect(1193,422,274,66,INK,'none',7)
    txt(1330,463,'输出标准 FLX1','Standard FLX1 file',22,'white',700)
    s.path('M188 528 V588 H1330 V493',BODY,2.5,True,'7 6')
    s.rect(472,558,595,52,'white')
    txt(769,594,'没有合格方案就返回同图原始 L 文件','Return the original L file if any check fails',22,INK,700)
    s.line(40,639,1500,639)
    t(40,682,tr('训练','Training'),21,SEA,700)
    t(178,682,tr('教师蒸馏和过程 GRPO，组内 32 条轨迹，无 KL 约束。','Teacher distillation and process GRPO with 32 trajectories per image, without a KL penalty.'),21,BODY)
    t(40,724,tr('响应估计','Responses'),21,SEA,700)
    t(178,724,tr('空间校准器根据原始重建修正动作模板，后续只需更新二次误差模型。','A spatial calibrator corrects the action templates using the initial reconstruction. A quadratic model tracks distortion.'),21,BODY)
    t(40,766,tr('接收端','Decoder'),21,SEA,700)
    t(178,766,tr('只解码最终文件。无需传输残差、掩码或动作序列。','Decode the selected file with FTIC-L. No residual, mask or edit sequence is transmitted.'),21,BODY)
    return s.end()

def comparison(zh,table):
    tr = lambda cn,en: cn if zh else en
    title = tr('相对原始 L 的目标重建增益','Target reconstruction gain relative to L')
    vals = {r['method']:r for r in read(table/'summary.csv')}
    pairs = {r['method']:r for r in read(table/'contrasts.csv') if r['reference']=='L'}
    n = int(vals['L']['images'])
    methods = ['C16','C32','Rule24','Teacher24','Init24','Static24','Distill24','Log24',
               'Plain24','S8','S16','S24','S32','R2','R4']
    names = dict(C16=tr('原逐步教师 · 16 步','Prior teacher · 16'), C32=tr('原逐步教师 · 4 轮','Prior teacher · 4 rounds'),
                 Rule24=tr('固定贪心','Greedy rule'), Teacher24=tr('相同校准的逐步教师','Stepwise teacher'),
                 Init24=tr('导数初始化','Initialization'), Static24=tr('重训静态打分','Retrained static'),
                 Distill24=tr('只蒸馏','Distillation'), Log24=tr('对数收益训练','Log reward'),
                 Plain24=tr('原校准器','Prior calibration'), R2=tr('两轮 · 共 32 步','2 rounds · 32 total'),
                 R4=tr('四轮 · 共 32 步','4 rounds · 32 total'))
    for i in (8,16,24,32):
        names['S'+str(i)]=tr(f'单轮 · {i} 步',f'1 round · {i} steps')
    s=Figure(1540,986,title)
    t=s.text
    t(38,55,title,37,INK,700)
    t(1495,53,tr(f'NUDT-SIRST   /   {n} 张',f'NUDT-SIRST   /   {n} images'),22,SEA,700,'end')
    s.line(38,82,1502,82,INK)
    left,right=440,915
    lo=min(0,math.floor(min(float(pairs[k]['lo']) for k in methods)))
    hi=max(3,math.ceil(max(float(pairs[k]['hi']) for k in methods)))
    xx=lambda val:left+(float(val)-lo)*(right-left)/(hi-lo)
    for x,heading in [(38,tr('方法','Method')),(left,tr('目标 PSNR 增益与 95% 区间','Target PSNR gain and 95% CI'))]:
        t(x,123,heading,21,BODY,700)
    for x,heading in [(1044,tr('增益 dB','Gain dB')),(1180,tr('策略调用','Calls')),(1322,tr('修正数','Edits')),(1489,tr('编码 ms','Encode ms'))]:
        t(x,123,heading,20,BODY,700,'end')
    sy = lambda i:166+i*43+int(i>=2)*14+int(i>=9)*14
    last=sy(len(methods)-1)
    boundaries=(2,9)
    s.rect(38,sy(methods.index('S24'))-30,1464,43,TEAL_BG)
    for j in range(lo,hi+1,max(1,math.ceil((hi-lo)/9))):
        if j!=2:
            s.line(xx(j),141,xx(j),last+20,LINE,1)
        t(xx(j),last+50,str(j),20,SEA if j==2 else DIM,700 if j==2 else 400,'middle')
    s.line(xx(2),141,xx(2),last+20,SEA,2,False,'5 6')
    for i,k in enumerate(methods):
        y=sy(i)
        if i in boundaries:
            s.line(38,y-37,1502,y-37,LINE,1.4)
        v=vals[k]
        p=pairs[k]
        col=ACCENTS.get(k,INK if i>=9 else DIM)
        t(49,y,k,21,col,700)
        t(189,y,names[k],20,col,600 if i>=9 else 400)
        s.line(xx(p['lo']),y-7,xx(p['hi']),y-7,col,3.2)
        for end in ('lo','hi'):
            s.line(xx(p[end]),y-14,xx(p[end]),y,col,2)
        s.dot(xx(p['gain']),y-7,7.5,col,'white',2)
        for xpos,value in [(1044,f"{float(p['gain']):+.3f}"),(1180,f"{float(v['actor_calls']):.2f}"),
                           (1322,f"{float(v['edits']):.1f}"),(1489,f"{float(v['seconds_mean_ms']):.1f}")]:
            t(xpos,y,value,22,col,700 if k in ACCENTS else 400,'end')
    s.line(38,869,1502,869,INK,2)
    t(38,911,tr('虚线为 +2 dB。按真值目标像素汇总平方误差，对图像进行 5,000 次配对重采样。',
             'Dashed line at +2 dB. Pooled target-pixel SSE with 5,000 paired image bootstrap samples.'),21,BODY)
    t(38,950,tr('调用、最终整数修正数与编码用时均为每图平均值。使用缓存预测，在 RTX 4090 上测量，单列的解码验证不计入。',
             'Means per image. RTX 4090, cached detector outputs, complete file generation. Independent decoder checks are excluded.'),21,BODY)
    return s.end()


def limits(values, ticks=5):
    lo,hi=min(values),max(values)
    span=max(hi-lo,.001)
    rough=span/ticks
    scale=10**math.floor(math.log10(rough))
    step=next(q*scale for q in [1,1.5,2,2.5,3,4,5,6,8,10] if q*scale>=rough)
    a=math.floor((lo-.03*span)/step)
    b=math.ceil((hi+.03*span)/step)
    return [step*i for i in range(a,b+1)]


def rates(zh,table):
    tr = lambda cn,en: cn if zh else en
    title=tr('六档量化下的完整文件与目标质量','Actual file rate and target quality across six quantizers')
    data=read(table/'points.csv')
    keys=['L','S24','R2','R4']
    groups={k:sorted([r for r in data if r['method']==k],key=lambda r:float(r['step']),reverse=True) for k in keys}
    assert all([float(r['step']) for r in rows]==[1.5,1.25,1.125,1,.875,.75] for rows in groups.values())
    assert not any(int(r['over']) for r in data)
    s=Figure(1540,813,title)
    t=s.text
    t(38,57,title,36,INK,700)
    for j,key in enumerate(keys):
        x=1106+106*j
        s.line(x,46,x+35,46,ACCENTS[key],3)
        s.marker(x+17,46,key,7)
        t(x+47,53,key,20,ACCENTS[key],700)
    s.line(38,91,1502,91,INK)
    top,bottom=192,609
    for gain in [False,True]:
        start=798 if gain else 40
        left=start+80
        end=start+660
        t(start,147,tr('B    同量化下相对 L 的增益','B    Gain over L at the same quantizer') if gain else
          tr('A    目标 PSNR 与实际码率','A    Target PSNR vs. measured rate'),26,INK,700)
        active=keys[1:] if gain else keys
        ys=limits([float(r[label]) for k in active for r in groups[k]
                   for label in (['lo','hi'] if gain else ['target'])]+([2.] if gain else []))
        xs=list(range(6)) if gain else limits([float(r['bpp']) for r in data],4)
        py=lambda y:bottom-(float(y)-ys[0])/(ys[-1]-ys[0])*(bottom-top)
        # Each quantizer has three offset intervals. Keep all inside the axes.
        pad=26 if gain else 0
        px=lambda x:left+pad+(float(x)-xs[0])/(xs[-1]-xs[0])*(end-left-2*pad)
        for y in ys:
            s.line(left,py(y),end,py(y),LINE,1.5)
            t(left-17,py(y)+7,f'{y:g}',20,DIM,400,'end')
        if gain:
            s.line(left,py(2.),end,py(2.),SEA,2,False,'5 6')
        for i,x in enumerate(xs):
            s.line(px(x),bottom,px(x),bottom+8,DIM)
            label=groups['L'][i]['step'] if gain else f'{x:g}'
            t(px(x),bottom+37,label,20,DIM,400,'middle')
        s.path(f'M{left} {top} V{bottom} H{end}',DIM,1.5)
        t(left-16,top-18,'dB',17,DIM,700,'end')
        t((left+end)/2,bottom+80,
          (tr('主潜变量量化步长','Main latent quantization step') if gain else
           tr('完整文件比特数 / 总像素数  (bpp)','Complete file bits per pixel (bpp)')),21,BODY,600,'middle')
        for j,k in enumerate(active):
            pos=[]
            for i,r in enumerate(groups[k]):
                x=px(i)+(j-1)*12 if gain else px(r['bpp'])
                y=py(r['gain' if gain else 'target'])
                pos.append((x,y))
                if gain:
                    s.line(x,py(r['lo']),x,py(r['hi']),ACCENTS[k],2.3)
                    for col in ['lo','hi']:
                        s.line(x-5,py(r[col]),x+5,py(r[col]),ACCENTS[k],2)
            s.path('M'+' L'.join(f'{x:g} {y:g}' for x,y in pos),ACCENTS[k],2.4 if gain else 3)
            for x,y in pos:
                s.marker(x,y,k,7.4)
    s.line(38,724,1502,724,INK)
    t(38,772,tr('折线仅连接实测点。右图误差线为 95% 配对区间。步长非 1 时，两侧都计入 CEL1 额外的 5 字节。',
                'Lines connect measurements. Paired 95% intervals in B. Each non-unit step includes five CEL1 header bytes on both sides.'),21,BODY)
    return s.end()


def adoption(zh,root):
    """Separate fixed-policy reconstruction quality and acceptance asymmetry."""
    tr = lambda cn,en: cn if zh else en
    title = tr('S24 的目标误差减少来自哪些图像','Which images contribute to the S24 reduction in target error?')
    s = Figure(1540,864,title)
    t = s.text
    t(40,56,title,36,INK,700)
    t(1500,53,tr('NUDT-SIRST  /  664 张','NUDT-SIRST  /  664 images'),21,SEA,700,'end')
    s.line(40,82,1500,82,INK)
    data = read(root/'test/adoption.csv')
    values = {(r['reference'],r['subset']):r for r in data if r['method']=='S24'}
    gain = {r['reference']:float(r['gain']) for r in read(root/'test/contrasts.csv') if r['method']=='S24'}
    panels = ('Teacher24','Distill24','Static24')
    names = [tr('两者均改写','Both edit'),tr('仅 S24 改写','S24 only'),
             tr('仅参照改写','Reference only'),tr('均沿用 L','Neither edits')]
    parts = ('both','method_only','reference_only','neither')
    t(40,127,tr('参照','Reference'),21,BODY,700)
    t(285,127,tr('实际交付结果','Final files'),21,BODY,700)
    t(553,127,tr('图片数','Images'),21,BODY,700,'end')
    t(840,127,tr('各组减少的误差占参照总误差的比例','Share of total reference error saved'),21,BODY,700,'middle')
    t(1270,127,tr('贡献','Contribution'),21,BODY,700,'end')
    t(1496,127,tr('组内增益 dB','Group gain, dB'),21,BODY,700,'end')
    xx = lambda value: 597+(value+10)*11.1
    for x in (-10,0,10,20,30,40):
        s.line(xx(x),150,xx(x),696,BODY if x==0 else LINE,1.3)
        t(xx(x),730,str(x)+'%',19,BODY,500,'middle')
    for i,ref in enumerate(panels):
        yy = 182+i*186
        if i:
            s.line(40,yy-35,1500,yy-35)
        total = sum(float(values[ref,k]['contribution_pct']) for k in parts)
        assert math.isclose(gain[ref],-10*math.log10(1-total/100))
        t(40,yy+15,ref,25,INK,700)
        t(40,yy+52,f'{gain[ref]:+.3f} dB',23,SEA,700)
        t(40,yy+88,tr('共减少 ','Total saved ')+f'{total:.2f}%',20,BODY)
        for j,k in enumerate(parts):
            r = values[ref,k]
            y = yy+j*40
            v,lo,hi = [float(r[f]) for f in ('contribution_pct','lo','hi')]
            assert -10<=lo<=hi<=40
            col = SEA if v>0 else OCHRE if v<0 else DIM
            t(285,y,names[j],21,INK)
            t(553,y,r['images'],22,INK,500,'end')
            s.rect(xx(min(0,v)),y-16,abs(xx(v)-xx(0)),18,
                   '#c2e1d9' if v>=0 else '#f2cdaf','none',2)
            s.line(xx(lo),y-7,xx(hi),y-7,col,2.5)
            for xpos in (lo,hi):
                s.line(xx(xpos),y-14,xx(xpos),y,col,2)
            s.dot(xx(v),y-7,6.7,col,'white',1.6)
            t(1270,y,(f'{v:+.2f}%' if v else '0'),22,col,700,'end')
            db = float(r['subset_gain'])
            t(1496,y,(f'{db:+.3f}' if db else '0'),22,col,600,'end')
    s.line(40,751,1500,751,INK)
    t(40,794,tr('正值表示 S24 减少目标平方误差。同一参照下四项贡献可相加，组内 dB 不可相加。',
          'Positive values favor S24. Four contributions sum to the total reduction in target SSE. Group dB values do not add.'),21,BODY)
    t(40,832,tr('按最终交付状态进行事后分组。误差线为按原图 5,000 次配对重采样的 95% 区间。',
          'Groups are defined after encoding. Intervals are paired image bootstrap estimates at 95% with 5,000 draws.'),21,BODY)
    return s.end()


def transfer(zh,root):
    tr = lambda cn,en: cn if zh else en
    title = tr('固定策略与检测器的跨数据集表现','Transfer with the policy and detector held fixed')
    s = Figure(1540,826,title)
    t = s.text
    t(40,56,title,36,INK,700)
    t(1500,53,tr('相对原始 L  /  目标增益 dB','TARGET GAIN vs L  /  dB'),21,SEA,700,'end')
    s.line(40,82,1500,82,INK)
    t(40,131,tr('A   全部图像','A   All images'),25,INK,700)
    t(826,131,tr('B   按预测与真值的交并比分组','B   S24 by predicted mask IoU'),25,INK,700)
    s.line(782,110,782,687,LINE,1.5)
    sources = [('test','NUDT-SIRST'),('IRSTD-1K','IRSTD-1K'),('SIRST','SIRST')]
    stats = {(r['run'],r['method'],r['section']):r for r in read(root/'support/support.csv')}
    for j,k in enumerate(('S24','R2','R4')):
        s.marker(53+j*124,176,k,8.5)
        t(73+j*124,183,k,21,ACCENTS[k],700)
    for j,label in enumerate(['IoU ≥ 0.5','IoU < 0.5']):
        s.dot(838+j*219,176,8,SEA if j==0 else 'white',SEA if j==0 else OCHRE,2.8)
        t(860+j*219,183,label,21,SEA if j==0 else OCHRE,700)
    def mark(r,x0,y,scale,variant):
        left,right,mid = [float(r[f]) for f in ('lo','hi','gain')]
        assert min(left,mid)>=0 and max(right,mid)<=scale
        x = lambda v: x0+340*v/scale
        color = ACCENTS[variant] if variant in ACCENTS else SEA if variant=='high' else OCHRE
        s.line(x(left),y,x(right),y,color,3)
        for end in (left,right):
            s.line(x(end),y-7,x(end),y+7,color,2)
        if variant in ACCENTS:
            s.marker(x(mid),y,variant,8)
        else:
            s.dot(x(mid),y,7,SEA if variant=='high' else 'white',color,2.5)
        return f'{mid:+.3f}'
    for x0,scale in ((280,6),(990,4)):
        for x in range(scale+1):
            px = x0+340*x/scale
            s.line(px,209,px,644,SEA if x==2 else LINE,1.5,False,'5 5' if x==2 else None)
            t(px,673,x,19,SEA if x==2 else DIM,700 if x==2 else 400,'middle')
    for i,(key,name) in enumerate(sources):
        y = 278+i*148
        if i:
            for x0,x1 in ((40,750),(820,1500)):
                s.line(x0,y-74,x1,y-74)
        n = stats[key,'S24','all']['images']
        t(40,y-5,name,23,INK,700)
        side = 256 if i==0 else 512
        t(40,y+31,f'n = {n}   ·   {side}²',20,DIM,500)
        t(820,y+7,name,22,INK,700)
        for j,k in enumerate(('S24','R2','R4')):
            yy = y+(j-1)*40
            r = stats[key,k,'all']
            text = mark(r,280,yy,6,k)
            t(739,yy+7,text,21,ACCENTS[k],700,'end')
        for j,k in enumerate(('high','low')):
            yy = y+(j-.5)*57
            r = stats[key,'S24',k]
            text = mark(r,990,yy,4,k)
            t(1431,yy+7,text,21,SEA if not j else OCHRE,700,'end')
            t(1498,yy+7,'('+str(r['images'])+')',18,DIM,500,'end')
    s.line(40,704,1500,704,INK)
    t(40,749,tr('每组均汇总真值目标像素的平方误差。虚线为 +2 dB。横线为图像配对 95% 区间，括号内为组内图像数。',
       'Pooled target-pixel error. Dashed line at +2 dB. Bars are 95% paired image intervals. Parentheses show image counts.'),21,BODY)
    t(40,787,tr('检测使用 NUDT 权重。掩码重叠仅用于事后统计，图像难度也可能不同。SIRST 为项目验证集。',
       'NUDT detector weights. Mask overlap is for analysis only. Image difficulty may also vary. SIRST is a validation set.'),21,BODY)
    return s.end()


def choices(zh,table):
    """Conditional first choices along S24's original path, including STOP."""
    tr=lambda a,b:a if zh else b
    rows={r['subset']:r for r in read(table/'conditional.csv')}
    n=int(next(r for r in read(table/'alternatives.csv') if r['method']=='S24')['images'])
    pos=[rows[str(i)] for i in range(1,25)]
    assert all(int(r['decisions'])==int(r['images']) for r in pos)
    assert int(rows['later']['decisions'])==sum(int(r['decisions']) for r in pos[1:])>0
    title=tr('一次打分后，首选动作如何变化','How the preferred action changes after one policy pass')
    s=Figure(1540,852,title)
    t=s.text
    t(38,55,title,36,INK,700)
    t(1495,53,tr(f'S24   /   {n} 张',f'S24   /   {n} images'),22,SEA,700,'end')
    s.line(38,82,1502,82,INK)
    t(38,133,tr('将部分输入恢复到首步时，首选动作改变的比例','Share of choices changed by resetting signals to their initial values'),24,INK,700)
    specs=[('static_changes','S24',tr('全部输入','All signals')),
           ('no_error_changes','R2',tr('失真相关','Distortion')),
           ('no_budget_changes','R4',tr('码率与步数','Rate and steps'))]
    for i,(_,k,tag) in enumerate(specs):
        x=115+i*275
        s.line(x,179,x+48,179,ACCENTS[k],4)
        s.marker(x+24,179,k,7)
        t(x+62,187,tag,22,BODY,600)
    xx=lambda i:116+i*36.1
    yy=lambda f:508-274*f
    for tick in (0,25,50,75,100):
        y=yy(tick/100)
        t(86,y+7,str(tick)+'%',20,DIM,400,'end')
        s.line(99,y,965,y)
    for key,k,_ in specs:
        points=[(xx(i),yy(int(r[key])/int(r['decisions']))) for i,r in enumerate(pos) if int(r['decisions'])]
        s.path('M'+' L'.join(f'{x:g} {y:g}' for x,y in points),ACCENTS[k],3.5)
        for x,y in points:
            s.marker(x,y,k,6)
    t(38,556,tr('进入每一步的图像数','Images reaching each decision'),22,INK,600)
    s.line(99,683,965,683)
    for i,r in enumerate(pos):
        v=int(r['images'])
        h=83*v/n
        s.rect(xx(i)-13,683-h,26,h,'#80a0ae')
        if i in (0,3,7,11,15,19,23):
            t(xx(i),591 if h>=80 else 675-h,f'{v}',19,BODY,600,'middle')
        t(xx(i),711,i+1,17,DIM,400,'middle')
    t(533,743,tr('决策序号','Decision number'),20,BODY,600,'middle')
    s.rect(999,106,503,626,FRAME,LINE,10)
    t(1025,152,tr('第 2 步及之后','After the first step'),26,INK,700)
    later=rows['later']
    count=int(later['decisions'])
    stops=int(later['stops'])
    t(1025,194,tr(f'{count:,} 次决策，含 {stops:,} 次停止',f'{count:,} decisions, including {stops:,} stops'),21,BODY)
    for i,(key,k,tag) in enumerate(specs):
        y=248+81*i
        ratio=int(later[key])/count
        t(1025,y,tag,22,BODY,500)
        t(1474,y,f'{ratio:.1%}',25,ACCENTS[k],700,'end')
        s.rect(1025,y+17,449,10,LINE,r=3)
        s.rect(1025,y+17,449*ratio,10,ACCENTS[k],r=3)
    s.line(1025,479,1474,479)
    saved=rows['later_committed']
    m=int(saved['decisions'])
    t(1025,528,tr('最后写入文件的动作','Edits retained in the final file'),23,INK,700)
    t(1025,571,tr(f'首步之后保留 {m:,} 个修改',f'{m:,} retained edits after step 1'),21,BODY)
    t(1025,624,tr('初始排序在第 10 名之后','Initial rank below the top 10'),20,BODY)
    t(1474,624,f"{int(saved['rank10'])/m:.1%}",24,SEA,700,'end')
    t(1025,677,tr('初始名次中位数','Median initial rank'),20,BODY)
    t(1474,677,f"{float(saved['median_rank']):g}",24,SEA,700,'end')
    s.line(38,764,1502,764,INK)
    t(38,800,tr('固定已到达的状态和同一批可行动作，在该步重新比较首选。三种变化可以重叠，不能相加。','At each visited state the feasible set is held fixed. The three changes can overlap and should not be added.'),21,BODY)
    t(38,832,tr('名次按当时可行动作的初始分数计算，包含停止选项。后续步骤对应的图像越来越少。','Ranks use the initial scores of currently feasible actions, including STOP. Fewer images contribute to later steps.'),21,BODY)
    return s.end()


def edges(zh,folder):
    """Box boundary versus surrounding gradient errors, on identical segments."""
    tr=lambda cn,en:cn if zh else en
    title=tr('预测框边界与相邻位置的误差变化','Contrast errors at and near the predicted box boundary')
    rows=[r for r in read(folder/'profile.csv') if r['radius']=='3' and r['subset']=='all']
    total=int(rows[0]['crossings'])
    methods=('S24','R2','R4')
    summary={r['method']:r for r in read(folder/'summary.csv') if r['radius']=='3' and r['subset']=='all'}
    assert total==65632 and all(int(r['crossings'])==total and int(r['images'])==664 for r in rows)
    s=Figure(1540,828,title)
    t=s.text
    t(38,55,title,35,INK,700)
    t(1495,53,tr('补充分析  /  664 张','POST-HOC   /   664 images'),21,SEA,700,'end')
    s.line(38,82,1502,82,INK)
    t(38,132,tr('A   相对 L 的平均绝对误差变化','A   Change in mean absolute error vs L'),25,INK,700)
    t(808,132,tr('B   框线与相邻位置的变化之差','B   Change at boundary minus change nearby'),25,INK,700)
    s.line(770,110,770,688,LINE,1.5)
    for i,k in enumerate(methods):
        x=146+i*204
        s.marker(x,188,k,8)
        t(x+22,196,k,22,ACCENTS[k],700)
    xx=lambda j:406+92*j
    yy=lambda v:590-4400*v
    s.rect(xx(0)-40,238,80,352,TEAL_BG)
    for i in range(5):
        v=i*.02
        y=yy(v)
        t(93,y+7,f'{v:.2f}',20,DIM,400,'end')
        s.line(108,y,707,y)
    s.line(xx(0),238,xx(0),590,SEA,2,dash='6 8')
    for k in methods:
        data={int(r['offset']):float(r['delta']) for r in rows if r['method']==k}
        assert sorted(data)==list(range(-3,4)) and min(data.values())>0 and max(data.values())<.08
        points=[(xx(j),yy(data[j])) for j in range(-3,4)]
        s.path('M'+' L'.join(f'{x:g} {y:g}' for x,y in points),ACCENTS[k],3.5)
        for x,y in points:
            s.marker(x,y,k,8)
    for j in range(-3,4):
        t(xx(j),626,f'{j:+d}' if j else '0',21,SEA if j==0 else BODY,700 if j==0 else 400,'middle')
    for j,lab in [(-2,tr('内侧','Inside')),(0,tr('跨越框线','Crossing')),(2,tr('外侧','Outside'))]:
        t(xx(j),670,lab,22,SEA if j==0 else BODY,600,'middle')
    t(808,188,tr('点为平均差值，横线为配对 95% 区间','Dots are pooled differences with paired 95% intervals'),21,BODY)
    xdiff=lambda v:1200+24800*v
    for i in (-2,-1,0,1,2):
        x=xdiff(i/200)
        s.line(x,241,x,598,SEA if not i else LINE,2 if not i else 1.4,dash='6 6' if not i else None)
        t(x,631,f'{i/200:+.3f}' if i else '0',19,SEA if i==0 else DIM,600 if i==0 else 400,'middle')
    for idx,(key,label) in enumerate([('excess_nearest',tr('紧邻 2 对','Nearest 2 pairs')),
                                       ('excess_neighbors',tr('两侧 6 对','All 6 pairs'))]):
        top=251+190*idx
        t(805,top,label,21,INK,700)
        for j,k in enumerate(methods):
            entry=summary[k]
            y=top+43+45*j
            mid,lo,hi=[float(entry[key+suf]) for suf in ('','_lo','_hi')]
            assert -.01<lo<=mid<=hi<.01
            t(811,y+7,k,20,ACCENTS[k],700)
            s.line(xdiff(lo),y,xdiff(hi),y,ACCENTS[k],3.0)
            for x in (xdiff(lo),xdiff(hi)):
                s.line(x,y-8,x,y+8,ACCENTS[k],2.5)
            s.marker(xdiff(mid),y,k,8)
    t(1182,678,tr('正值表示误差增加更集中于框线','Positive values indicate a localized increase'),21,BODY,500,'middle')
    s.line(38,707,1502,707,INK)
    t(38,754,tr(f'每条线段只穿过一次边界。固定 {total:,} 条线段，沿框内到框外采样。误差为相邻亮度差相对原图的绝对偏差，单位为灰度级。',
                f'Each of {total:,} segments crosses once. The error is the absolute change in adjacent-pixel contrast, in gray levels.'),21,BODY)
    t(38,791,tr('按原图配对重采样 5,000 次。框线邻域误差增加，但框线相对邻域的额外差值区间均跨过零。不能由此判定感知上的接缝。',
                'All local-excess intervals include zero (5,000 image bootstrap draws). This does not measure perceptual visibility.'),21,BODY)
    return s.end()


def render(root,out):
    out.mkdir(exist_ok=True,parents=True)
    for lang in ('zh','en'):
        zh=lang=='zh'
        for name,svg in [('method',method(zh)),('results',comparison(zh,root/'test')),('rates',rates(zh,root/'rates')),
                         ('adoption',adoption(zh,root)),('transfer',transfer(zh,root)),
                         ('choices',choices(zh,root/'mechanism')),('edges',edges(zh,root/'seam'))]:
            (out/f'{name}-{lang}.svg').write_text(svg,encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    render(a.root,a.out or a.root/'figures')
