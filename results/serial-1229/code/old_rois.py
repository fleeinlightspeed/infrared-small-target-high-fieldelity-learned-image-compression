"""Image-by-image checks for old ROI files, independent of their aggregate scores."""
from pathlib import Path
from report import ROOT,load,read,save_csv,aligned,compare
from collections import defaultdict
import sys,json
def check(arm,old,sub='roihold'):
    base,new=load(arm,'hold')
    path=ROOT.parent/'reduced-followup'/sub
    original=read(path/'rows.json')
    groups=defaultdict(list)
    for r in original:groups[r['method']].append(r)
    aligned(base,groups['L'],True)
    cmp=compare(groups[old],new)
    aligned(new,groups[old])
    m=read(ROOT/'runs'/arm/'hold'/'config.json')['jobs'][0]
    ref=next(z for z in read(path/'config.json')['jobs'] if z['name']==old)
    dif={k:[ref.get(k),m.get(k)] for k in ref.keys()|m.keys() if k!='name' and m.get(k)!=ref.get(k)}
    differences=[]
    for a,b in zip(new,groups[old]):
        if a['sha']==b['sha']:
            assert all(a[z]==b[z] for z in ('luma_sha','sse','bg','edits','size'))
        else:differences.append(dict(image=a['name'],before=b['sse'],new=a['sse'],edits_before=b['edits'],edits_after=a['edits']))
    row=dict(arm=arm,reference=old,collection=sub,**cmp,settings=dif,differences=differences)
    (ROOT/'runs'/arm/'historical.json').write_text(json.dumps(row,indent=1))
    table=[{k:json.dumps(z) if k=='settings' else z for k,z in read(p).items() if k!='differences'} for p in sorted((ROOT/'runs').glob('*/historical.json'))]
    save_csv(ROOT/'historical.csv',table)
    print('archive',old,'{identical} identical / 64, Δ {delta:+.6f}'.format(**cmp),'changed',dif)
if __name__=='__main__':check(*sys.argv[1:])
