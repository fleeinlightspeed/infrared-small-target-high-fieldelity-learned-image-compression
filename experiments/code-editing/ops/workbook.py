"""Build a static workbook from independently audited tables, without formula caches."""
import argparse,csv,json,math,sys
import xlsxwriter,openpyxl
from pathlib import Path
from labels import short
root=Path(__file__).resolve().parents[1]
def read(f):
 with f.open(encoding='utf-8-sig')as h:return list(csv.DictReader(h))
def num(v):
 if not isinstance(v,str) or v=='':return None if v=='' else v
 try:return int(v)
 except ValueError:
  try:return float(v)
  except ValueError:return v
def columns(s):
 return [tuple(i.split('|')) for i in s.split(',')]
def pretty(k):return short(k).replace(' · 2k',' · 2,000 步')
def workbook(blocks,file):
 tables=[]
 for item in blocks:
  title,name=item.split('=',1);p=root/name
  st=json.loads((p/'stats.json').read_text())
  audit=json.loads((p/'audit.json').read_text())
  detail=json.loads((p/'details.json').read_text())
  assert st['names'] and audit['n']==len(st['names'])
  data=[]
  for r,a in zip(st['rows'],audit['rows']):
   assert r['label']==a['label'] and r['bytes']==a['byte_count']
   data.append(dict(**{**r,**a},exp=title,method=pretty(r['label'])))
  tables.append((title,p,st,audit,detail,data))
 wb=xlsxwriter.Workbook(file,{'strings_to_urls':False,'strings_to_formulas':False})
 wb.set_properties({'title':'目标重建与实际码流','author':'FTIC 实验记录'})
 def fmt(**kw):
  return wb.add_format({'font_name':'Microsoft YaHei','font_size':10,'valign':'vcenter',**kw})
 h1=fmt(font_color='white',font_size=15,bold=True,bg_color='#14364B')
 n1=fmt(font_color='#315465',bg_color='#EAF4F3',font_size=10)
 heading=fmt(font_color='white',bg_color='#09685F',bold=True)
 pos=fmt(font_color='#00645F',bg_color='#E0F4EA')
 neg=fmt(font_color='#903D20',bg_color='#FFEDE2')
 styles={}
 for j,bg in enumerate(('#ffffff','#F2F7F7')):
  for flag,pattern in [('text',None),('n','#,##0'),('d','0.000'),('s','+0.000;-0.000;0.000'),('p','+0.00"%" ;[Red]-0.00"%" ;0.00"%"'),('q','0.000000'),('r','0.0000')]:
   styles[j,flag]=fmt(bg_color=bg,font_color='#163747',**({'num_format':pattern}if pattern else {}))
 def sheet(name,title,note,cols,rows,freeze=2):
  ws=wb.add_worksheet(name);ws.hide_gridlines(2);ws.set_zoom(90);ws.set_tab_color('#16766D')
  ws.merge_range(0,0,0,len(cols)-1,title,h1);ws.merge_range(1,0,1,len(cols)-1,note,n1)
  ws.set_row(0,33);ws.set_row(1,28);ws.set_row(2,25)
  ws.set_default_row(19)
  for j,(k,h,w,t) in enumerate(cols):
   ws.write(2,j,h,heading);ws.set_column(j,j,int(w))
   if t=='s' and rows:
    ws.conditional_format(3,j,2+len(rows),j,{'type':'cell','criteria':'>','value':0,'format':pos})
    ws.conditional_format(3,j,2+len(rows),j,{'type':'cell','criteria':'<','value':0,'format':neg})
  for i,r in enumerate(rows,3):
   for j,(k,h,_,t) in enumerate(cols):
    if k not in r:raise KeyError((name,k))
    x=r[k] if t=='text' else num(r[k])
    assert x is None or isinstance(x,(int,float,str)),x
    ws.write(i,j,x,styles[(i-3)%2,t])
  ws.autofilter(2,0,len(rows)+2,len(cols)-1);ws.freeze_panes(3,freeze)
  ws.set_landscape();ws.fit_to_pages(1,0);ws.repeat_rows(0,2)
  return ws
 both=columns('exp|实验范围|24|text,method|方法|30|text')
 combined=[v for *_,data in tables for v in data]
 sheet('主要结果','01　解码效果与完整文件长度','同一实验范围内比较。增益为方案减去该组基线。目标按全部 GT 像素汇总，逐目标一栏先把每个目标的 MSE 等权平均。',both+columns('n|图数|9|n,objects|目标数|10|n,target_px|目标像素|12|n,bytes|总字节|12|n,bpp|实际 bpp|14|q,rate_pct|字节变化|12|p,target|目标 dB|12|d,target_gain|目标增益|13|s,target_lo|95% 下界|13|d,target_hi|95% 上界|13|d,instance|逐目标 dB|13|d,bg|背景 dB|12|d,bg_gain|背景增益|13|s,full|全图 dB|12|d,dists|DISTS ↓|13|q,improved|改善图数|12|n,worse|下降图数|12|n,longer|增大图数|12|n,base_stream|与基线相同|13|n,label|记录键|24|text'),combined)
 sheet('区间与感知','02　按图配对的 95% 区间','用相同图像索引重采样 5,000 次。单张图没有区间。DISTS 表示全图感知差异，其变化为负值时有改善。',both+columns('n|图数|10|n,target_gain|目标增益|13|s,target_lo|下界|12|d,target_hi|上界|12|d,inst_gain|逐目标增益|15|s,inst_lo|下界|12|d,inst_hi|上界|12|d,bg_gain|背景增益|13|s,bg_lo|下界|12|d,bg_hi|上界|12|d,rate_pct|字节变化|12|p,rate_lo|下界|12|p,rate_hi|上界|12|p,dists_delta|DISTS 变化|16|q,dists_lo|下界|14|q,dists_hi|上界|14|q'),combined)
 sheet('字节分解','03　比特流分项核验','每个样本集在列内求和。外层头、步长字段、稀疏标记等内部头、超先验 z 与主码流 y 的字节数相加等于完整文件。',both+columns('n|张数|10|n,head|固定头 B|12|n,step_info|步长 B|12|n,side|内部头 B|12|n,zbytes|超先验 B|13|n,ybytes|主码流 B|13|n,byte_count|总量 B|13|n,zbytes_diff|超先验变化 B|17|n,ybytes_diff|主流变化 B|17|n,byte_count_diff|总变化 B|14|n,median_dy|Δy 中位数|15|r,t_opt_median|优化秒数中位数|21|d,t_verify_mean|试编码核验秒数均值|24|d'),combined)
 subs=[];pairs=[];gates=[];details=[];trace=[];fullc=[]
 for label,p,st,audit,d,data in tables:
  subs.extend(dict(r,exp=label,method=pretty(r['label']))for r in d['subgroups'])
  gates.extend(dict(r,exp=label,method=pretty(r['tag']+'_raw')) for r in d['gates'])
  pairs.extend(dict(r,exp=label,left=pretty(r['before']),right=pretty(r['after']))for r in st['pairs'])
  for v in read(p/'decoded.csv'):details.append(dict(v,exp=label,method=pretty(v['label'])))
  if (p/'trajectory.csv').exists():
   for v in read(p/'trajectory.csv'):
    trace.append(dict(v,exp=label,method=pretty(v['tag']+'_raw'),target=10*math.log10(65025*int(v['target_px'])/float(v['target_sse']))))
  if not fullc:fullc=read(p/'candidates.csv')
 sheet('分组','04　按原始标注目标分组','命中要求预测核心与 GT 目标至少有一个重合像素。小目标指面积至多 16 个像素。组内无样本时略过。',both+columns('subset|分组|17|text,images|含此类图数|15|n,n|目标数|12|n,pixels|像素数|12|n,instance|逐目标 dB|14|d,instance_gain|逐目标增益|15|s,inst_lo|下界|12|d,inst_hi|上界|12|d,target|像素 dB|12|d,target_gain|像素增益|13|s,target_lo|下界|12|d,target_hi|上界|12|d'),subs)
 sheet('限长筛选','05　有多少张图能找到可用解','每列统计至少有一个候选通过相应条件的图数。通过三项要求同一个候选同时过关。计入退回基线的图片。',both+columns('n|总图数|10|n,distinct_trials|试编码次数|15|n,size|不增大|12|n,full|全图误差过关|16|n,both|两条件同时|16|n,pred|预测损失改善|16|n,all_three|同时过三项|16|n,used|选中编辑候选|16|n,raw_size|末步未变大|16|n,raw_full|末步全图过关|16|n,raw_extra100|末步多 ≥100 B|18|n,raw_median_dy|末步 Δy 中位数|19|r'),gates)
 sheet('两两比较','06　所有配对差值','正值表示后者的目标 PSNR 更高。码率以完整文件汇总计算，未做 BD-Rate 外推。',columns('exp|实验范围|24|text,left|前者|30|text,right|后者|30|text,gain_db|目标增益 dB|18|s,lo|95% 下界|14|d,hi|95% 上界|14|d,bytes_pct|字节变化|15|p'),pairs)
 sheet('逐图实测','07　按图像检索','这里的 dB 表示单图 GT 目标像素的 PSNR。图片汇总取全部像素的误差之和，直接平均本表的 dB 会得到不同数值。',both+columns('name|文件名|16|text,pts|目标像素|13|n,step|步数|10|n,tgt|目标 dB|14|d,background|背景 dB|14|d,dists|DISTS ↓|14|q,byte_count|字节|10|n,zbytes|超先验 B|13|n,ybytes|主流 B|12|n,dy|Δy|13|r,dz|Δz|13|r,err_factor|整图 SSE 比|17|r,w_factor|预测损失比|16|r,sse|目标 SSE|16|d'),details,3)
 if trace:
  sheet('首图轨迹','08　首图各个已验证的候选','不同步数和步长对应的真实封包。GT 指标由独立解码器事后计算，没有用来选择码流。',both+columns('name|文件名|16|text,step|步数|10|n,dy|Δy|13|r,dz|Δz|13|r,bytes|字节|12|n,delta_bytes|额外字节|14|n,target|目标 dB|13|d,dists|DISTS ↓|14|q,pred_ratio|预测损失比|16|r,full_ratio|整图误差比|17|r,objective|选择代价|14|q,sha|文件 SHA-256|70|text'),trace)
 sheet('主表候选','09　主表所有实际编码候选','不含原始的备用帧。末步与限长选择各由独立的编码端规则确定。Z 只列最终交付的文件，优化内部的试编码次数单独记录。',columns('tag|方法记录键|21|text,name|文件名|15|text,step|步数|10|n,bytes|字节|10|n,delta_bytes|额外字节|14|n,raw|末步|10|n,cap|限长选中|14|n,size_ok|字节过关|12|n,error_ok|全图过关|13|n,pred_better|加权改善|13|n,dy|Δy|13|r,dz|Δz|13|r,full_ratio|整图 SSE 比|15|r,pred_ratio|预测损失比|16|r,zbytes|超先验 B|13|n,ybytes|主流 B|12|n,step_info|步长 B|12|n,magic|格式|12|text'),fullc)
 def enrich(file):
  result=[]
  for title,p,*_ in tables:
   if not (p/file).exists():continue
   for r in json.loads((p/file).read_text()):
    k=r['label'] if 'label'in r else r['tag']+'_raw'
    result.append(dict(r,exp=title,method=('A 原版' if k=='A' else pretty(k))))
  return result
 ref=enrich('versus_A.json')
 single_steps=[]
 for title,p,st,au,*_ in tables:
  if not (p/'original_a.json').exists():continue
  src=json.loads((p/'original_a.json').read_text())
  dists={v['label']:v['dists']for v in au['rows']}
  ref.extend(dict(r,exp=title,method=pretty(r['label']),dists=dists[r['label']])for r in src['rows'])
  for r in src['stops']:
   tag,stop=r['label'].split('@')
   step,kind=stop.split('_')
   single_steps.append(dict(r,exp=title,method=pretty(tag+'_raw'),step=int(step),policy='可回退'if kind=='single'else '直接输出'))
 if single_steps:
  sheet('单停止点','A　每次只保留一个停止点','均相对 A。直接输出只需要编码这个候选，可回退还需原版文件。不同停止点共用数值相同的前缀。',both+columns('step|停止步数|12|n,policy|选择规则|13|text,n|图数|10|n,bytes|总字节|14|n,bpp|实际 bpp|14|q,rate_pct|字节变化|13|p,target|目标 dB|14|d,target_gain|增益|13|s,target_lo|下界|12|d,target_hi|上界|12|d,instance|逐目标 dB|14|d,bg|背景 dB|14|d,base_stream|与 A 相同|13|n,longer|超 A 图数|13|n'),single_steps)
 if ref:
  sheet('相对原版 A','10　以相同设备上的原版 A 为参照','均为 4090 实测。以 A 评价效果，限长方案的长度上限取各自的原始文件。L 路线仍可能比 A 大。',both+columns('n|图数|9|n,bytes|总字节|12|n,bpp|实际 bpp|14|q,rate_pct|字节变化|13|p,target|目标 dB|12|d,target_gain|目标增益|13|s,target_lo|95% 下界|13|d,target_hi|95% 上界|13|d,instance|逐目标 dB|13|d,inst_gain|逐目标增益|15|s,inst_lo|下界|11|d,inst_hi|上界|11|d,bg|背景 dB|12|d,bg_gain|背景增益|13|s,full|全图 dB|12|d,dists|DISTS ↓|13|q,improved|改善图数|12|n,worse|下降图数|12|n,longer|增大图数|12|n'),ref)
 changes=enrich('index_changes.json')
 if changes:
  sheet('潜变量改动','11　实际发生变化的位置','主潜变量为 16 × 16 个空间位置和多个通道。改动计数均为每图平均，含沿用 L 的帧。提示框与相邻格由预测生成，百分比按改动位置总数统计。',both+columns('n|张数|8|n,adopted|新码流|10|n,y_n|主索引总数|14|n,z_n|超先验索引数|16|n,y_integer_mean|主索引改动|14|d,y_integer_median|主改动中位数|16|d,z_integer_mean|超先验改动|14|d,y_changed|主反量化差异数|18|d,z_changed|超先验反量化差异数|22|d,y_cells_mean|主空间位置数|16|d,inside_box_pct|提示框内占比|16|p,inside_near_pct|含邻格占比|16|p,box_area_pct|框的面积比例|16|p,near_area_pct|含邻格面积比|17|p,active_new|新增活跃通道|16|d,active_off|关闭活跃通道|16|d'),changes)
 gaps=enrich('rate_gap.json')
 if gaps:
  sheet('估计与实际','12　末步的码率变化是否与估计一致','预测值按硬量化符号的估计码长差加上新增步长字段。实际值计入完整文件。误差为实际增量减预计增量，正数表示比预想的更长。',both+columns('n|张数|8|n,est_delta_pct|估计变化|12|p,actual_delta_pct|实测变化|12|p,est_B_mean|估计字节差|15|d,actual_B_mean|实际字节差|15|d,gap_median|误差中位 B|15|d,abs_gap_mean|平均绝对误差 B|18|d,abs_gap_p95|绝对误差 P95 B|18|d,r|相关系数|13|r,est_saving|预计不增张数|16|n,real_saving|实际不增张数|16|n,missed_overflow|预计不增却超限|18|n,plus_header_only|扣步长即不超限|18|n,full_factor_median|全图误差比中位数|21|r,pred_factor_median|权重误差比中位数|21|r'),gaps)
 detector=enrich('detector.json')
 if detector:
  sheet('重建后检测','13　用固定的 MSHNet 复查解码结果','原图上的 MSHNet 也用于提供编码提示。检测率用真值连通域是否有像素重合统计。与 L 的 IoU 差为百分点。目标与背景环带的对比度绝对误差以灰度级计。',both+columns('n|图数|10|n,iou|像素 IoU %|13|d,iou_vs_L|相对 L|11|s,iou_vs_L_lo|下界|11|d,iou_vs_L_hi|上界|11|d,precision|精确率 %|13|d,recall|召回率 %|13|d,tp|真阳性像素|14|n,fp|假阳性像素|14|n,fn|漏检像素|13|n,hit|命中目标|12|n,count|总目标|11|n,prior|缓存命中|12|n,saved|保持命中|12|n,recovered|新增命中|12|n,small_hit|小目标命中|14|n,small|小目标数|13|n,contrast_mae|对比度误差|14|r,contrast_mae_vs_L|误差变化|13|r,contrast_mae_vs_L_lo|下界|11|r,contrast_mae_vs_L_hi|上界|11|r'),detector)
 context=enrich('context.json')
 if context:
  sheet('弱目标','14　真值局部对比度与漏检分组','低对比度按全部 664 张原图中的目标与背景环平均亮度差绝对值的第 25 百分位为界，含并列。目标增益相对 L，Z 的差值以 Z 为参照。',both+columns('subset|分组|18|text,cutoff|分位点|12|r,images|图数|10|n,objects|目标数|11|n,pixels|像素数|11|n,hit|预测命中|12|n,instance|逐目标 dB|14|d,instance_vs_L|逐目标相对 L|16|s,instance_vs_L_lo|95% 下界|12|d,instance_vs_L_hi|95% 上界|12|d,instance_vs_A|逐目标相对 A|17|s,instance_vs_Z|逐目标相对 Z|16|s,instance_vs_Z_lo|95% 下界|12|d,instance_vs_Z_hi|95% 上界|12|d,target|像素汇总 dB|16|d,target_vs_L|像素增益|13|s,target_vs_L_lo|95% 下界|12|d,target_vs_L_hi|95% 上界|12|d'),context)
 data_dir=tables[0][1].parent
 collection=data_dir.parent
 if (data_dir/'object_context.csv').exists()and any(len(t[2]['names'])==664 for t in tables):
  sheet('目标属性','15　根据原始标注和原图统计的 8 连通域','每行一个目标。差值等于目标均值减去膨胀 3 像素环带均值。命中像素来自 MSHNet 核心，框内像素按 1.5 倍外包框、边长至少 16 像素计算。',columns('name|图片|17|text,obj|目标序号|13|n,area|目标面积|13|n,ring|环带面积|13|n,target_mean|目标均值|13|d,background_mean|环带均值|13|d,std|环带标准差|15|d,difference|差值|13|d,absolute|绝对值|14|d,covered|命中像素|14|n,inside_box|框内像素|14|n,low|低对比度|13|n'),read(data_dir/'object_context.csv'))
 train=[];budgets=[]
 for scope,lab in [('train_screen','局部退火训练筛选'),('joint_train','联合搜索训练筛选'),('pair_train','联合轮数训练筛选')]:
  d=data_dir/scope
  if not (d/'screen.json').exists():continue
  for record in json.loads((d/'screen.json').read_text()):
   train.append(dict(record,exp=lab,method=pretty(record['tag'])))
  if (d/'budgets.json').exists():
   for a in json.loads((d/'budgets.json').read_text()):budgets.append(dict(a,exp=lab,method=pretty(a['tag'])))
 if train:
  sheet('训练集筛选','16　在 16 张训练图上按预测误差筛选','预测加权及核心误差均来自编码器可见的预测图，不使用 GT。训练切分的 dB 不与真值目标 PSNR 混用。',both+columns('images|图数|10|n,used|换帧|10|n,raw_rate|末步字节变化|17|p,rate|限长字节变化|17|p,raw_gain_proxy|末步加权增益|17|s,gain_proxy|限长加权增益|17|s,core_gain_proxy|限长核心增益|17|s,tag|记录键|22|text'),train)
 budgets+=enrich('budgets.json')
 if budgets:
  sheet('搜索开销','17　整数搜索的候选与试编码开销','混合版累加两条分支的候选评估和试编码次数。修改数为最终接受整数与起点的差异个数，择优次数表示选择了联合方案。',both+columns('n|图数|10|n,mean_edits|平均修改数|15|d,mean_joints|平均双点步数|17|d,mean_rounds|平均轮数|15|d,mean_proposals|平均候选数|15|d,mean_measured|平均评估次数|18|d,mean_attempts|平均试编码次数|19|d,max_attempts|最多试编码次数|19|n,reused|沿用 L|12|n,chosen_pair|择优次数|14|n,core_proxy|预测核心增益|16|s,score_proxy|加权增益|13|s,actual_delta|完整字节变化|18|p,tag|记录键|24|text'),budgets)
 joint=[]
 for title,p,*_ in tables:
  if not (p/'versus_Z.json').exists():continue
  for a in json.loads((p/'versus_Z.json').read_text()):
   joint.append(dict(a,exp=title,method=pretty(a['method']),scope={'all':'全部','first32':'首 32 张','remaining':'后 632 张'}[a['scope']]))
 if joint:
  sheet('联合搜索与 Z','18　不同候选构造方式与固定 Z 的直接配对','每项差值以相同图上的 Z 为基准。首 32 张用于观察方法，后 632 张单列。试验均满足各自图像的 L 文件上限。',both+columns('scope|范围|16|text,n|图数|11|n,gain|目标增益|13|s,lo|95% 下界|13|d,hi|95% 上界|13|d,inst|逐目标增益|16|s,inst_lo|95% 下界|13|d,inst_hi|95% 上界|13|d,bg|背景增益|15|s,bg_lo|95% 下界|12|d,bg_hi|95% 上界|12|d,win|改善图数|13|n,loss|下降图数|13|n,bpp|实际 bpp|13|q,change_bytes|总字节差|14|n,change_pct|字节变化|13|p'),joint)
 author=next((p for p in [data_dir/'author/audit.json',root/'tables/author/audit.json']if p.exists()),None)
 if author:
  sheet('公开程序','19　徐通达公开的基础退火组件与独立封包','两张样例按全图 RGB 计算 PSNR，单独测试公开 Ballé 模型。重封装仅换超先验，主整数和解码像素相同。',columns('name|样例|16|text,init_rgb|原始 dB|14|d,edited_rgb|编辑 dB|14|d,init_est|起始估算 bpp|18|q,initial_bpp|起始实测 bpp|18|q,last_est|编辑估算 bpp|18|q,edited_bpp|编辑实测 bpp|18|q,best_bpp|重封装 bpp|17|q,initial_bytes|原始 B|12|n,edited_bytes|编辑 B|12|n,best_bytes|重封装 B|15|n,edited_z|编辑 z|13|n,best_z|替换后 z|14|n,max_abs_diff|最大像素差|17|q'),json.loads(author.read_text()))
 summary=collection/'checks/timing_summary.csv'
 if summary.exists():
  entries=[dict(a,method=pretty(a['tag']+'_raw'))for a in read(summary)]
  sheet('独占计时','20　4090 顺序运行的时间（秒）','每种方法先预热一张。实际计时从读入图像和预测图开始，含候选编码与解码核对。搜索时间由各方法各自记录。',columns('method|方法|29|text,n|计时图数|12|n,wall_mean|平均耗时|16|d,wall_median|耗时中位数|16|d,wall_min|最短|13|d,wall_max|最长|13|d,search_mean|搜索平均|15|d,search_median|搜索中位数|16|d,exact|逐字节相同|16|n,tag|记录键|25|text'),entries)
 dna=enrich('dna.json')
 if dna:
  sheet('另一检测器','21　DNANet 在解码图上的检测','预测掩码由 MSHNet 提供，DNANet 只在码流选定后用于评测。原始输入直接用 RGB，解码输出按照亮度复制三通道。',both+columns('n|图数|10|n,iou|像素 IoU %|13|d,iou_vs_L|相对 L|11|s,iou_vs_L_lo|下界|11|d,iou_vs_L_hi|上界|11|d,precision|精确率 %|13|d,recall|召回率 %|13|d,tp|真阳性像素|14|n,fp|假阳性像素|14|n,fn|漏检像素|13|n,hit|命中目标|12|n,count|总目标|11|n,small_hit|小目标命中|14|n,small|小目标数|13|n'),dna)
 centroids=[]
 for title,file1 in [('MSHNet','detector_centers.json'),('DNANet','dna_centers.json')]:
  for rec in enrich(file1):centroids.append(dict(rec,det=title))
 if centroids:
  sheet('质心匹配','22　以质心距离检查目标定位','预测与真值质心距离严格小于 3 像素，一对一匹配。Fa3 为未匹配预测区域中的像素占百万图像像素的比值。',both+columns('det|检测器|16|text,images|图数|10|n,match|匹配目标|13|n,objects|目标数|10|n,extra|未匹配区域|15|n,pixels|未匹配像素|15|n,pd3|Pd3 %|14|d,delta_pd|相对 L|14|s,pd_lo|95% 下界|12|d,pd_hi|95% 上界|12|d,fa3|Fa3|14|d,delta_fa|Fa3 相对 L|16|d,fa_lo|95% 下界|12|d,fa_hi|95% 上界|12|d'),centroids)
 estimates=[];resample=[]
 for title,p,*_ in tables:
  if not (p/'factorial.json').exists():continue
  for r in json.loads((p/'factorial.json').read_text()):
   estimates.append(dict(r,exp=title,method={'pair_16':'16 轮换联合','pair_32':'32 轮换联合','more_z':'Z 延长','more_pair':'联合延长','interaction':'交互效应'}[r['comparison']],unit='%'if r['metric']=='bytes'else 'dB',measure={'target_sse':'目标','bg_sse':'背景','instance_mse_sum':'逐目标','bytes':'总字节'}[r['metric']],scope={'all':'全部','first32':'首 32 张','remaining':'后 632 张'}[r['scope']]))
 if estimates:
  sheet('搜索消融','23　候选组成与搜索轮数的交叉对照','交互效应是两个轮数下联合转变收益的差值。字节变化用比值表达，单位另列。',both+columns('scope|范围|14|text,n|图数|10|n,measure|指标|15|text,change|差值|14|s,lo|95% 下界|14|s,hi|95% 上界|14|s,unit|单位|11|text,comparison|列名|20|text'),estimates)
 decisions=[]
 for title,t in [('公开 Ballé 七档','poolB'),('项目 L 七档','poolL'),('项目 L 早停','pool664'),('项目局部退火','poolLocal')]:
  where=data_dir/t
  if not (where/'pooled.json').exists():continue
  def nick(m):
   name={'base':'原帧','Zlocal':'Z','papers':'合并论文','papers_Z':'合并论文与 Z'}
   if t=='poolLocal':name.update(papers='项目变体合并',papers_Z='项目变体与 Z')
   return name.get(m,pretty(m+'_raw'))
  for q in json.loads((where/'pooled.json').read_text())['rows']:
   name=q['method'];key,lim=name.rsplit('_',1)if name.endswith(('_batch','_frame'))else(name,'origin')
   resample.append(dict(q,exp=title,method=nick(key),lim={'batch':'整批','frame':'逐图','origin':'对照'}[lim]))
  for q in read(where/'decisions.csv'):
   key=q['group']
   if not key.endswith('_batch'):continue
   decisions.append(dict(q,exp=title,method=nick(key[:-6]),source=nick(q['source'])))
 if resample:
  sheet('整批限长','24　离线共享上限与逐图上限','每次从相同确认过的候选文件中选一份，整批分配使用真实字节与预测误差。大于原帧的张数单独列出。',both+columns('lim|预算|12|text,n|图数|10|n,bytes|总字节|13|n,bpp|实际 bpp|16|q,slack|剩余字节|13|n,over|超过原帧|13|n,extra|单张最大变化|18|n,target|目标 PSNR|17|d,target_gain|目标增益|13|s,instance_gain|逐目标增益|16|s,bg_gain|背景增益|14|s,frame_gap|相对逐图|14|s,mean_dists|DISTS|13|q,source_counts|入选计数|55|text'),resample)
  sheet('字节分配','25　整批策略下各图的字节与来源','选中来源根据帧文件与编码记录匹配。未改动表示与该方法的逐图上限输出逐字节一致。',both+columns('name|图片|15|text,source|来自|28|text,step|步数|11|n,zidx|超先验档位|14|n,bytes|字节|10|n,relative|相对原帧|14|n,score|预测误差|14|d,same|未改动|10|n,sha|文件校验|68|text'),decisions)
 sensitivities=[];tails=[]
 for title,p,*_ in tables:
  if not (p/'robustness.json').exists():continue
  for r in json.loads((p/'robustness.json').read_text()):sensitivities.append(dict(r,exp=title,method=pretty(r['label']),control=pretty(r['control'])))
  if (p/'tails.csv').exists():
   for r in read(p/'tails.csv'):tails.append(dict(r,exp=title,method=pretty(r['label']),control=pretty(r['control'])))
 if sensitivities:
  sheet('逐图影响','26　逐目标分位点、改善与退化个数、单图影响','分位点按每个独立目标的 dB 差值计算。删一范围来自轮流去掉一张图的目标像素增益。',both+columns('control|参照|24|text,objects|目标数|12|n,p10|10% 分位|13|s,p50|中位数|13|s,p90|90% 分位|13|s,improved|提升 ≥1 dB|17|n,worse|下降 ≥1 dB|17|n,improved_3|提升 ≥3 dB|17|n,worse_3|下降 ≥3 dB|17|n,gain|像素增益|13|s,min_omit|删一最低|14|s,max_omit|删一最高|14|s,largest_shift|最大变化|13|d,influential|影响最大图像|19|text'),sensitivities)
 if tails:
  sheet('极端样例','27　每种对照中变化最大的目标','每种方法和参考最多各列 5 个提升与 5 个下降最大的目标，专门用于定位失效案例。',both+columns('control|参照|24|text,name|图片|16|text,obj|连通域编号|15|n,area|面积|12|n,hit|核心命中|13|n,before|参考 MSE|15|d,after|该方法 MSE|16|d,delta|变化 dB|15|s'),tails)
 export_data=next((data_dir/q/'external.json' for q in ('external201','external32')if (data_dir/q/'external.json').is_file()),None)
 if export_data:
  content=json.loads(export_data.read_text())
  aliases={'A':'A 原版','L':'项目 L','Z16':'Z 16 轮','Z32':'Z 32 轮','Pair16':'联合 16 轮','Pair32':'联合 32 轮','gao_raw':'Gao 直接','gao_cap':'Gao 限长','li02_raw':'Li 直接','li02_cap':'Li 限长'}
  groups={'all':'全部','remaining':'余下 169 张','first32':'首 32 张'}
  out=[dict(q,method=aliases[q['label']],exp=groups[q['scope']]) for q in content['summary']]
  sheet('跨域汇总','28　IRSTD-1K 的原生 512 像素实测','每个分组在相同输入上复算。MSHNet 使用 NUDT 的权重。漏检 PSNR 按原图预测核心未覆盖的目标等权计算。',both+columns('images|图数|11|n,objects|目标数|11|n,pixels|目标像素|15|n,bytes|总字节|13|n,bpp|实际 bpp|14|q,target|目标 dB|13|d,instance|逐目标 dB|16|d,bg|背景 dB|13|d,miss|未覆盖目标|15|n,miss_psnr|漏检目标 dB|17|d,iou|像素 IoU %|16|d,original_iou|原图 IoU %|16|d,detected|命中数|13|n,longer|超过 L 张数|16|n,reuse|沿用 L 张数|16|n,small|小目标数|15|n,small_psnr|小目标 dB|14|d,covered_psnr|命中 dB|14|d'),out)
  pairs=[dict(q,method=aliases[q['label']],exp=groups[q['scope']],ref=aliases[q['ref']]) for q in content['comparisons']if q['label']!=q['ref']]
  sheet('跨域差值','29　IRSTD-1K 上的配对收益','所有差值均为方法相对同一行中参照的变化。质量以 dB 为单位，码率列按实际总字节的百分比变化，IoU 列为百分点。',both+columns('ref|参照|18|text,images|图数|11|n,target|目标增益|15|s,target_lo|下界|12|s,target_hi|上界|12|s,instance|逐目标增益|17|s,instance_lo|下界|12|s,instance_hi|上界|12|s,rate|码率变化|14|p,bg|背景增益|15|s,iou|IoU 变化|14|s,iou_lo|下界|12|s,iou_hi|上界|12|s,wins|改善图数|14|n,loss|下降图数|14|n,covered|命中增益|12|s,covered_lo|命中下界|12|s,covered_hi|命中上界|12|s,miss|漏检增益|12|s,miss_lo|漏检下界|12|s,miss_hi|漏检上界|12|s,small|小目标增益|15|s,small_lo|小目标下界|15|s,small_hi|小目标上界|15|s'),pairs)
  records=[dict(q,method=aliases[q['label']],exp=q['name'],target=10*math.log10(65025*int(q['target_px'])/float(q['target_sse'])),bpp=int(q['bytes'])*8/512**2) for q in read(export_data.parent/'by_image.csv')]
  sheet('跨域逐图','30　IRSTD-1K 的逐文件结果','第一列为公开输入文件名。实际传输仅计整帧二进制文件。',columns('exp|图名|19|text,method|方法|21|text,object_count|目标数|12|n,target_px|目标像素数|17|n,target|目标 dB|15|d,bytes|字节|11|n,bpp|实际 bpp|15|q,target_sse|目标 SSE|17|d,bg_sse|背景 SSE|18|d,tp|真阳性像素|15|n,fp|假阳性像素|15|n,fn|假阴性像素|15|n,hit|命中目标|15|n,sha|文件校验值|70|text'),records)
 fusion=next((data_dir/k/'combination.json' for k in ('combine664','combine32')if (data_dir/k/'combination.json').is_file()),None)
 if fusion:
  content=json.loads(fusion.read_text())
  aliases={'L':'L 原始','TPair32':'双点 32 轮','TLongZ':'单点 32 轮','Zlocal':'Z 16 轮',
           'Z16_32':'单点 16 或 32 轮','Pair16_32':'双点 16 或 32 轮','either32':'两种 32 轮',
           'integers':'全部整数搜索','Pair32_papers':'双点 32 轮加论文候选','all':'全部候选'}
  ranges={'first32':'首 32 张','remaining':'余下 632 张','all':'全部'}
  combine=[dict(v,exp=ranges[v['scope']],method=aliases[v['label']])for v in content['summary']]
  sheet('多路选择','31　同图多个真实码流的选择','每张图只能传输一个完整文件。先按 L 的字节和整图误差上限筛选，再按预测误差最小的规则确定，最后按 SHA256 读取解码指标。',both+columns('n|图数|10|n,bytes|总字节|14|n,bpp|实际 bpp|14|q,target|目标 dB|14|d,instance|逐目标 dB|16|d,small|小目标 dB|15|d,miss|漏检 dB|14|d,bg|背景 dB|13|d,from_base|沿用 L|12|n,from_TPair32|双点 32 轮|16|n,from_TLongZ|单点 32 轮|16|n,from_TPair16|双点 16 轮|16|n,from_Zlocal|单点 16 轮|16|n,papers|论文候选|15|n'),combine)
  contrasts=[dict(v,exp=ranges[v['scope']],method=aliases[v['label']],ref=aliases[v['ref']])for v in content['paired']if v['label']!=v['ref']]
  sheet('多路差值','32　多跑几种方法的贡献','相对同一行列出的参照，图像为重采样单位。改善与下降按目标真值像素误差区分，换图按最终文件校验值区分。',both+columns('ref|参照|21|text,n|图数|10|n,changed|换图|10|n,wins|改善|10|n,loss|下降|10|n,target|目标增益 dB|16|s,target_lo|95% 下界|14|s,target_hi|95% 上界|14|s,instance|逐目标增益|16|s,bg|背景增益|14|s,rate|相对字节 %|16|s,prediction|预测分数改善 dB|21|s'),contrasts)
 if (data_dir/'rescue/rescue.json').exists():
  doc=json.loads((data_dir/'rescue/rescue.json').read_text())
  labels={'A':'原版 A','L':'项目 L','Z':'单点 16 轮','Pair32':'双点 32 轮','direct':'补充后搜索','selected':'二选一'}
  parts={'all':'全部','hit':'原命中','miss':'原漏检','small':'≤16 像素','recovered':'新增覆盖','uncovered':'仍未覆盖'}
  rescued=[dict(v,exp='全部',method=labels[v['label']])for v in doc['summary']]
  sheet('补充预测','33　对原扩展框以外的预测增加搜索','使用 DNANet 与 MSHNet 两个检测器。逐图长度以 L 为上限，增益与文件变化相对于原双点 32 轮。',both+columns('n|图数|10|n,bytes|总字节|13|n,bpp|实际 bpp|14|q,rate|字节变化|12|p,target|目标 dB|14|d,gain|增益|13|s,lo|下界|12|d,hi|上界|12|d,bg|背景 dB|13|d,wins|改善图数|12|n,loss|退化图数|12|n,changed|文件改变数|15|n'),rescued)
  groups=[dict(v,exp=parts[v['subset']],method=labels[v['label']])for v in doc['groups']]
  sheet('补充预测分组','34　原漏检对象与新增覆盖','以原始 MSHNet 核心判定命中。按图配对重采样。新增覆盖只表示预测和标注相交。各列增益均相对于原双点 32 轮。',both+columns('images|图数|10|n,num|目标数|11|n,area|目标像素|12|n,instance|逐目标 dB|14|d,delta|逐目标增益|14|s,lo|下界|12|d,hi|上界|12|d,target|像素 dB|13|d,target_delta|像素增益|13|s,target_lo|下界|12|d,target_hi|上界|12|d,valid|有效抽样数|14|n'),groups)
 base_dir=tables[0][1].parent
 quick=next((base_dir/name for name in ('phase664','budget664') if (base_dir/name/'filtered.json').is_file()),None)
 groups={'first32':'首 32 张','all':'完整 664 张','remaining':'后 632 张'}
 if quick:
  records=json.loads((quick/'filtered.json').read_text())
  results=[dict(v,exp=groups[v['scope']],method=pretty(v['label']),ref=pretty(v['reference'])) for v in records['comparisons']]
  sheet('无搜索对照','A　一次封包的实际长度与重建效果','按范围和参照列筛选。dB 差为方法减参照。每组按图配对重采样，区间仅针对本次工作点。',
   both+columns('ref|参照|26|text,n|图像数|12|n,bytes|字节|13|n,bpp|实际 bpp|14|q,rate_pct|字节变化|15|p,target|目标 dB|13|d,target_gain|目标差|12|s,target_lo|下界|12|s,target_hi|上界|12|s,instance_gain|逐目标差|14|s,small_gain|小目标差|14|s,miss_gain|漏检差|13|s,bg_gain|背景差|12|s,full|全图 dB|13|d,improved|改善张数|13|n,worse|退化张数|13|n,shorter|更短|12|n,longer|更长|12|n,same|等长|12|n'),results,3)
  detect=[dict(v,exp=groups[v['scope']],method=pretty(v['label']),net={'dna':'DNANet','msh':'MSHNet'}[v['detector']])for v in records['detection']]
  sheet('无搜索检测','B　从解码亮度计算两个检测器的输出','IoU 与 Pd 用百分数，Fa 为每百万像素的未匹配区域。检测器基于相同的 3 像素匹配规则。',
   both+columns('net|检测器|18|text,n|图数|12|n,tp|TP|12|n,fp|FP|12|n,fn|FN|12|n,iou|IoU %|12|d,objects|目标数|12|n,matched|匹配数|12|n,pd3|Pd %|12|d,fa3|Fa|12|d,false_count|未匹配数|14|n'),detect,3)
  details_fast=read(quick/'details.csv')
  def scaled(row):
   sse=float(row['target_sse']);pixels=float(row['target_px']);objs=float(row['object_count'])
   db=lambda a,b:10*math.log10(65025*a/b) if b>0 else None
   return dict(row,method=pretty(row['label']),target=db(pixels,sse),instance=db(objs,float(row['instance_mse_sum'])),
               bg=db(65536-pixels,float(row['bg_sse'])),bpp=int(row['bytes'])/8192)
  sheet('无搜索逐图','C　每张测试图的码流和浮点亮度误差','GT 统计直接取自解码结果。相同码流可能使用不同的解码处理，文件和重建分别列出摘要。',
   columns('name|文件名|16|text,method|方法|30|text,bytes|字节|11|n,bpp|实际 bpp|14|q,target_px|目标像素|12|n,target_sse|目标 SSE|16|d,target|目标 dB|13|d,instance|逐目标 dB|14|d,bg|背景 dB|13|d,object_count|目标数|12|n,small_count|小目标数|12|n,miss_count|漏检数|12|n,sha|文件 SHA-256|72|text,luma_sha|亮度 SHA-256|72|text'),[scaled(x)for x in details_fast])
  sheet('逐目标明细','D　解码结果的每个独立目标','连通域编号从 1 开始。命中要求 GT 与原始预测核心至少相交 1 像素。面积以像素计。',
   columns('name|图像|18|text,obj|连通域编号|15|n,method|方法|29|text,area|面积|14|n,hit|命中|14|n,mse|均方误差|18|d'),[dict(v,method=pretty(v['label']))for v in read(quick/'instances.csv')])
  charges=read(quick/'side.csv')
  sheet('补偿层字节','E　计数、地址与局部信号','每个域用 2 字节地址，另用 1 或 3 字节存信号，每图用 1 字节计数。覆盖像素包括所有写入位置。',
   columns('name|图像|17|text,mode|分支|23|text,profile|每域信号字节|16|n,components|预测域数|13|n,anchors|覆盖像素|13|n,targets|其中 GT 像素|16|n,base|主层字节|14|n,extra|附加字节|14|n,bytes|文件字节|14|n'),charges)
 split=[]
 for title,p,*_ in tables:
  if (p/'vs_a_splits.json').exists():
   for v in json.loads((p/'vs_a_splits.json').read_text()):
    split.append(dict(v,exp=title,method=pretty(v['label']),segment=groups[v['scope']]))
 if split:
  sheet('分段相对 A','F　首批探索和后续验证分列','所有方法统一对照原版 A。使用整图配对抽样。后 632 张不属于外部数据。',
   both+columns('segment|范围|16|text,n|图数|11|n,bpp|实际 bpp|14|q,rate_pct|字节变化|14|p,target|目标 dB|13|d,target_gain|目标差|12|s,target_lo|下界|12|s,target_hi|上界|12|s,instance_gain|逐目标差|13|s,small_gain|小目标差|13|s,miss_gain|漏检差|13|s,bg_gain|背景差|12|s'),split,3)
 timing=base_dir.parent/'checks/fast_summary.json'
 if timing.exists():
  timings=[dict(v,label=pretty(v['route'])if v['route']not in ('Unit','Sharp','Feed')else pretty('Aone_'+v['route']+'_raw')) for v in json.loads(timing.read_text())]
  sheet('同卡计时','G　图像到完整码流，再到重建亮度','同步 GPU 计时。编码包括原图转换、所需的目标预测和熵编码，解码包括解封与亮度修正。单位均为毫秒。',
   columns('label|方法|30|text,n|图数|10|n,repeat|重复|10|n,prepare_avg|准备与预测|15|d,pack_avg|余下编码|15|d,encode_avg|编码均值|15|d,encode_median|编码中位数|15|d,encode_p95|编码 P95|15|d,decode_avg|解码均值|15|d,decode_median|解码中位数|15|d,decode_p95|解码 P95|15|d,total_avg|合计|14|d,relative|相对耗时|14|d,peak_mb|峰值 MiB|14|d'),timings)
 wb.close()
 book=openpyxl.load_workbook(file,read_only=True,data_only=True)
 assert book['主要结果'].max_row==3+len(combined)
 assert book['逐图实测'].max_row==3+len(details)
 assert book['主表候选'].max_row==3+len(fullc)
 assert abs(book['主要结果']['G4'].value-combined[0]['bpp'])<1e-9
 print('xlsx checked',file,len(book.sheetnames),'sheets',len(details),'decoded outcomes',len(fullc),'packet candidates')
 book.close()
if __name__=='__main__':workbook(sys.argv[2:],root/sys.argv[1])
