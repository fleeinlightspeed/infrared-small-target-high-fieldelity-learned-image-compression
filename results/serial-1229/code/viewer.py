"""Pack the verified stream results into a self-contained local comparison sheet."""
import json,csv,hashlib
from pathlib import Path
from report import ROOT,read,load,aligned
def heading(k):
    p=ROOT/'notes'/(k+'-plan.md')
    if not p.is_file():return k
    x=p.read_text().strip().splitlines()[0].strip('# ')
    return x.partition(' · ')[-1]
def details(k):
    p=ROOT/'notes'/(k+'.md')
    if not p.is_file():return ''
    return ' '.join(line for line in p.read_text().splitlines()[1:] if line and not (line.startswith('2026-') and line.endswith(' UTC')))
def family(k):
    if k.startswith('X') and int(k[1:])>=4:return '必要步骤复核'
    if k.startswith(('X','J')):return 'Delta 与训练依赖'
    if k.startswith(('G','H','P')):return '起始误差'
    if k.startswith(('W','I','O','F')):return '观测与分块'
    if k.startswith(('Z',)):return 'Z 搜索与学生'
    if k.startswith(('Y',)):return 'S24 训练'
    if k.startswith(('A','B')):return '分块奖励'
    if k.startswith(('R','Q','N','L')):return 'ROI 与早期策略'
    if k.startswith(('T','D','U','M','K','V','S')):return '动作训练'
    return '基准与规则'
def export():
    configs={}
    for split in ('hold','test'):
        paths=(ROOT/'runs').glob('*/'+split+'/verified.json')
        docs=sorted([read(p) for p in paths],key=lambda x:x['metrics']['start'])
        if not docs:continue
        ref='E00' if split=='hold' else 'E01'
        base=load(ref,split)[0]; arms={}
        def scale(rows):return [[q['sse'],q['size'],q['edits'],q['sha'],q.get('reason',''),q.get('trial_bytes')] for q in rows]
        for doc in docs:
            m=doc['metrics']
            k=m['arm']; l,v=load(k,split)
            aligned(base,l,True)
            pairs=[[q,g['delta'],g['lo'],g['hi']] for q,g in doc['contrasts'].items()]
            orig=read(ROOT/'assets'/(k+'-frozen.json'))['source'] if split=='test' and k!='E01' else k
            arms[k]=dict(m=m,f=family(orig),title=heading(orig),d=details(k),r=scale(v),
                         pair=pairs,from_arm=orig,extra=details(orig) if orig!=k else '')
            arms[k]['tiny_sse']=sum(o['sse'] for q in v for o in q['objects'] if o['area']<=16)
        names=[q['name'] for q in base]
        configs[split]=dict(ref=ref,names=names,px=[q['target'] for q in base],l=scale(base),arms=arms)
        configs[split].update(tiny_sse=sum(o['sse'] for q in base for o in q['objects'] if o['area']<=16),
                              tiny_n=sum(o['area']<=16 for q in base for o in q['objects']))
    bands={}
    for rows in ('necessary_hold','necessary_other'):
        with (ROOT/(rows+'.csv')).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                k=r['arm'];ref=r['parent']
                x=configs['hold']['arms'][k]
                pair=[ref,*[float(r[key]) for key in ('delta','lo','hi')]]
                found=next((v for v in x['pair'] if v[0]==ref),None)
                if found:assert all(abs(a-b)<1e-10 for a,b in zip(found[1:],pair[1:]))
                else:x['pair'].append(pair)
                if rows=='necessary_hold':
                    bands[k]=[ref,float(r['joint_lo']),float(r['joint_hi'])]
                    import math
                    assert abs(float(r['small'])-10*math.log10(configs['hold']['tiny_sse']/x['tiny_sse']))<1e-9
    assert len(bands)==8
    from report import compare
    size_pairs={}
    def tiny(r):return [dict(a,sse=sum(o['sse'] for o in a['objects'] if o['area']<=16)) for a in r]
    examples=[('test',k,'E01') for k in ('C02','CG01','CI06','CI04','C03')]+[('test','CG04','CG01'),('hold','X11','M07')]
    examples.extend([('test','CI03','CI02'),('hold','X09','X01')])
    examples.extend(('hold',k,e[0]) for k,e in bands.items())
    for split,k,ref in examples:
        a,b=[load(arm,split)[1] for arm in (ref,k)]
        x=configs[split]['arms'][k]
        if not any(v[0]==ref for v in x['pair']):
            p=compare(a,b)
            x['pair'].append([ref,p['delta'],p['lo'],p['hi']])
        p=compare(tiny(a),tiny(b))
        size_pairs[k+'/'+ref]=[p['delta'],p['lo'],p['hi']]
    data=dict(configs=configs,bands=bands,sizes=size_pairs)
    template=(ROOT/'code/viewer.html').read_text()
    dst=ROOT/'VIEW.html'
    dst.write_text(template.replace('/*SCORED*/null',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')))
    print(dst.name,dst.stat().st_size,'bytes',[(s,len(d['arms'])) for s,d in configs.items()])
if __name__=='__main__':export()
