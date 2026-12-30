"""Verify coverage of published 64-image ROI settings. Separate exact outputs and literal schedules."""
from report import read,ROOT,save_csv
from pathlib import Path
def run():
    src=ROOT.parent/'reduced-followup/roihold'
    jobs=read(src/'config.json')['jobs']
    refs={j['name']:j for j in jobs}
    assert len(refs)==26
    rows=[]
    for method,j in refs.items():
        opts=[]
        for f in (ROOT/'runs').glob('*/historical.json'):
            r=read(f)
            if r['reference']!=method or r['collection']!='roihold':continue
            opts.append(r)
        if not opts:
            print('missing',method);continue
        t=sorted(opts,key=lambda z:(len(z['settings']),z['arm']))[0]
        print(method,t['arm'],t['identical'],','.join(t['settings']))
        rows.append(dict(arm=t['arm'],reference=method,n=64,gain_delta=t['delta'],
                         identical=t['identical'],changes=' '.join(t['settings'])))
    save_csv(ROOT/'roi26.csv',rows)
    assert len(rows)==26 and all(r['identical']==64 and r['gain_delta']==0 for r in rows)
    print('verified',sum(t['identical'] for t in rows),'files')
if __name__=='__main__':run()
