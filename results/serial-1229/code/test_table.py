"""Side-by-side frozen holdout and historical-test values. No model selection."""
from ledger import ROOT, read, title

def write():
    ids={'E01':'E00'}
    for p in sorted((ROOT/'assets').glob('*-frozen.json')):
        a=read(p)
        assert a['arm'] not in ids
        ids[a['arm']]=a['source']
    assert len(ids)==39 and len(set(ids.values()))==39
    rows=[]
    for k,src in ids.items():
        p=ROOT/'runs'/k/'test'/'verified.json'
        if not p.exists() or not (ROOT/'notes'/(k+'.md')).is_file(): continue
        test=read(p)
        dev=read(ROOT/'runs'/src/'hold'/'verified.json')
        v=test['metrics']
        assert v['n']==664 and v['synth']==v['oversize']==0 and v['L_bytes']==568707
        vs='参照' if k=='E01' else '{delta:+.3f} [{lo:+.3f}, {hi:+.3f}]'.format(**test['contrasts']['E01'])
        l=test['contrasts']['L']
        label=title(src) if src!='E00' else '原 R4'
        s=(f"| [{k}](notes/{k}.md) | [{src}](notes/{src}-plan.md) {label} | {dev['metrics']['gain']:+.3f} "
           f"| **{v['gain']:+.3f}** | {vs} | {v['bg']:+.4f} | {l['win']}/{l['tie']}/{l['loss']} "
           f"| {v['byte_returns']} | {v['bytes']:,} | {v['ms']:.0f} / {v['L_ms']:.0f} |")
        rows.append((v['start'],s))
    lines=['# 冻结条件在两份图上的对照','',
       f'当前已核验 {len(rows)-1} / 38 个冻结条件，另有原版 E01。表中按实际完成次序排列。条件和检查点在各自开始确认前锁定。[方案](CONFIRM_PLAN.md) · [多组分析约定](ROUTES_PLAN.md) · [逐项解释](LEDGER.md)','',
       '目标与背景均是解码后的合并增益，单位 dB。第一列链接到单项解读，第二列链接到对应开发配置。95% 区间按 664 张图成对重采样，未作多组校正。三种子结果请看整组汇总，不取表中的最高种子。历史测试集以前用过。','',
       '每张图与同图原始 L 对比，编码侧重建次数和超长交付数都为零，L 合计 568,707 字节。退回是试码超长次数。完整编码均值和该次 L 均值并列，单位毫秒。服务器重连前后 L 耗时有漂移。','',
       '| 编号 | 开发配置 | 64 张 | 664 张 | 相对 E01 和区间 | 背景 | 对 L 胜/平/负 | 退回 | 总字节 | 编码 / L |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    (ROOT/'TEST.md').write_text('\n'.join(lines+[s for _,s in sorted(rows)])+'\n')
if __name__=='__main__':write()
