"""Render quantitative 32×32 luminance samples included in the decoded data."""
import base64,csv,json,math
from layout import page
def read(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def extract(table,labels):
    stats=json.loads((table/'stats.json').read_text())
    groups={}
    refs={}
    for method,label in labels:
        if method=='L':tag,kind='Zlocal','base'
        else:tag,kind=method.rsplit('_',1)
        obs=read(table/'evaluated'/tag/'objects.csv')
        for o in obs:
            if o['kind']!=kind:continue
            name=o['name'];ident=(name,int(o['obj']))
            details=(int(o['area']),bool(int(o['hit'])))
            data=refs.setdefault(ident,dict(meta=details,values={}))
            assert data['meta']==details
            mse=float(o['mse'])
            data['values'][method]=10*math.log10(65025/mse)if mse>0 else None
            if method=='L':
                groups.setdefault((details[1],details[0]<=16),ident)
    wanted=[groups[k]for k in ((1,True),(1,False),(0,True),(0,False)) if k in groups]
    samples=json.loads((table/'patches.json').read_text())
    assert list(samples)==stats['names']
    out=[]
    for key in wanted:
        name,no=key
        area,hit=refs[key]['meta']
        picture=samples[name]
        j=next(i for i,q in enumerate(picture['cuts'])if q['id']==no)
        crop=picture['cuts'][j]
        entry=dict(name=name,no=no,area=area,hit=hit,left=crop['left'],top=crop['top'],
            pixels=[crop['ref'],crop['mask'],crop['pred']],db=[],byte=[],same=[])
        for method,label in labels:
            meta=picture['options'][method]
            entry['db'].append(refs[key]['values'][method])
            entry['same'].append(meta['sha']==picture['options']['L']['sha'])
            entry['pixels'].append(meta['pixel'][j])
            entry['byte'].append(meta['packet'])
        assert all(len(base64.b64decode(q))==1024*(1 if i<3 else 4) for i,q in enumerate(entry['pixels']))
        out.append(entry)
    return out
def sheet(s):
    labels=[('L','原始 L'),('L100_gao_cap','Gao 限长'),('L100_li02_cap','Li 限长'),('Zlocal_raw','Z')]
    samples=extract(s.p,labels)
    hdr=['原图','真值与预测']+[label for k,label in labels]
    body='''<style>.mic{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;text-align:center;align-items:start}
    .mic canvas{image-rendering:pixelated;display:block;width:100%;height:96px;border:1px solid #d6ddde}
    .mic div small{font-size:8pt}.michead{font-size:9pt;background:#16384e;color:white;padding:4px}
    .mr{display:flex;justify-content:space-between;font-size:9pt;margin:9px 0 3px}
    .mic div:last-child small{color:#007365;font-weight:700}</style>'''
    body+='<p class="lead">按原图是否命中、面积是否超过 16 像素分组，依照预定顺序展示每组遇到的第一个目标。下方数字是该目标的 PSNR 和对应整帧字节数。若完全沿用 L 的原始文件则直接标出。</p>'
    body+='<div class="mic michead">'+''.join('<div>'+k+'</div>'for k in hdr)+'</div>'
    for i,q in enumerate(samples):
        label='原图命中'if q['hit'] else '原图漏检'
        body+=f'<div class="mr"><b>{label}　·　{q["area"]} 像素</b><span>{q["name"]}　第 {q["no"]} 个目标　图块左上角 ({q["left"]}, {q["top"]})</span></div>'
        body+='<div class="mic">'
        for c in range(6):
            line=['32 × 32 原图','绿 / 橙 / 蓝'][c] if c<2 else (f'{q["db"][c-2]:.2f} dB' if q['db'][c-2]is not None else '∞ dB')+' · '+str(q['byte'][c-2])+' B'
            if c>2 and q['same'][c-2]:line='沿用 L 原帧'
            body+=f'<div><canvas width="32" height="32" id="tile{i}_{c}"></canvas><small>{line}</small></div>'
        body+='</div>'
    body+='''<script>(()=>{const data='''+json.dumps(samples,separators=(',',':'))+''';
    data.forEach((q,i)=>{const fields=q.pixels.map((t,k)=>{const b=Uint8Array.from(atob(t),c=>c.charCodeAt(0));return k<3?b:new Float32Array(b.buffer);});
    for(let c=0;c<6;c++){
       let ctx=document.getElementById('tile'+i+'_'+c).getContext('2d'),im=ctx.createImageData(32,32);
       for(let p=0;p<1024;p++){
          const y=fields[c<2?0:c+1][p],m=fields[1][p],d=fields[2][p];
          const rgb=c===1?(m&&d?[0,219,148]:m?[255,141,41]:d?[31,151,255]:[22,45,59]):[y,y,y];
          im.data.set([...rgb,255],4*p);
       }
       ctx.putImageData(im,0,0);
    }})})()</script>'''
    body+='<div class="box">第二列显示 32 × 32 图块内的真值与预测核心。<b style="color:#00735b">绿色</b>为两者重叠，<b style="color:#994509">橙色</b>标出只有真值的位置，<b style="color:#0056ae">蓝色</b>标出只有预测的位置。其余各列统一使用 0–255 亮度刻度，不拉伸局部对比度。</div>'
    body+='<p class="note">图块按像素放大，仅用于定位。PSNR 用裁剪前的浮点亮度与整个真值连通域计算。Gao 可调主步长，Li 采用 1∶0.2，两者均使用 100 步限长版本。图块展示不参与选包。</p>'
    return page('从真实码流中查看目标细节','局部对照　/　按固定顺序取样',body)
