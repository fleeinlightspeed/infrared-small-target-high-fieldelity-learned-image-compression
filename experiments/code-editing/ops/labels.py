import re
FAST={'Fold':'亮度取模','Center':'最近中心','BudgetFold':'背景量化 + 取模','BudgetCenter':'背景量化 + 最近中心',
      'Block':'误差块','BudgetBlock':'背景量化 + 误差块','A':'A 原版','Blind':'仅解码卷积','One':'单点','Three':'三点','Guided':'三点 + 卷积',
      'Slim':'背景量化','Aligned':'背景量化 + 三点','AlignedNet':'背景量化 + 三点 + 卷积'}
def short(x):
    if x in FAST:return FAST[x]
    if x.startswith('Project_'):return short('P100_'+x[8:])
    if x.startswith('A100_'):return 'A + '+short('L100_'+x[5:])
    if x.startswith('A5_'):return 'A + Gao 5 步'+(' · 限长'if x.endswith('_cap')else '')
    if x.startswith('Aone_'):
        method={'Sharp':'核心锐化','Feed':'残差反馈','Unit':'单整数修正'}[x.split('_')[1]]
        return 'A + '+method+(' · 限长'if x.endswith('_cap')else '')
    fixed={'input':'原图','input_gray':'原图转亮度','A':'A 原版','B':'Ballé 原始','L':'L 原始','Zlocal_raw':'Z 整数搜索','B7_raw':'Gao 七档','B7_cap':'Gao 七档 · 限长','B7_dz1':'Gao 固定 Δz',
           'L7_raw':'Gao 七档','L7_cap':'Gao 七档 · 限长','L7_dz1':'Gao 固定 Δz'}
    if x in fixed:return fixed[x]
    ablations={'TPair32':'联合搜索 32 轮','TrPair32':'联合搜索 32 轮','TControl18':'18 个单点','TPair16':'联合搜索 16 轮','TLongZ':'Z 延长至 32 轮','TMix':'Z 与联合搜索择优',
               'TrControl18':'18 个单点','TrControlZ':'Z 独立复算','TrPair16':'联合搜索 16 轮','TrLongZ':'Z 延长至 32 轮',
               'TrMix':'Z 与联合搜索择优','TrainZ':'Z 整数搜索','P100_Whole':'全图活跃通道',
               'P100_Local':'局部固定权重','P100_Switch':'局部切换权重','P100_STE':'局部直通估计'}
    if x in ablations:return ablations[x]
    if x.rsplit('_',1)[0]in ablations:
        return ablations[x.rsplit('_',1)[0]]+(' · 限长'if x.endswith('_cap')else '')
    a=x.split('_')
    if len(a)<2:return x
    title={'naive':'Gao 固定步长','gao':'Gao 调整 Δy','li':'Li 25∶1','li02':'Li 1∶0.2','li00':'Li 1∶0','li10':'Li 1∶1'}.get(a[1],a[1])
    if a[0]=='W100':title='W · '+('Li' if a[1]=='li' else title)
    if a[0] in ['Lfull','Bfull']:title+=' · 2k'
    if a[-1]=='cap':title+=' · 限长'
    return title
def long(x):
    if x in ['L','B','Zlocal_raw'] or x.startswith('B7_') or x.startswith('L7_'):return short(x)
    return short(x).replace('固定步长','固定 Δy 与 Δz').replace(' · 2k',' · 2,000 步')
