"""Audit single paired SplitProxy training and validation runs."""
from upstream_check import compare,read
from report import ROOT
import json,sys

def run(name,mode):
    d=ROOT/'runs'/name/'fit'
    r=ROOT.parent/'z-split'/mode
    new,old=read(d/'manifest.json'),read(r/'manifest.json')
    keys=['protocol','stream','split','delta','trainer','hard','inputs','labels','fold','torch','syntheses',
          'entropy_coding','seed','initial','target','batches','actor_parameters','frozen_input_sha','updates']
    assert all(new[k]==old[k] for k in keys)
    assert new['mode']==old['mode']==mode
    assert new['split_updates']==old['split_updates']==(591362 if mode=='joint' else 0)
    if mode=='joint':
        ctrl=read(ROOT/'runs/Z14/fit/manifest.json')
        assert all(new[k]==ctrl[k] for k in keys)
    assert len(new['history'])==len(old['history'])==40 and new['updates']==280
    assert set(old['outputs'])==set(new['outputs'])
    comparisons=[compare(d/f,r/f) for f in new['outputs']]
    for a in comparisons:
        f=a['file']
        assert a['actual']==new['outputs'][f] and a['old']==old['outputs'][f]
    doc=dict(arm=name,mode=mode,updates=new['updates'],split_trainable=new['split_updates'],
             same_epochs=sum({k:x[k] for k in x if k!='elapsed'}=={k:y[k] for k in y if k!='elapsed'} for x,y in zip(new['history'],old['history'])),outputs=comparisons)
    (d.parent/'z_joint_checked.json').write_text(json.dumps(doc,indent=1))
    print(name,mode,doc['updates'],'updates',doc['split_trainable'],'trainable in Split',doc['same_epochs'],
          'identical logs',[(c['file'],c['exact_contents']) for c in comparisons])
    assert all(c['exact_contents'] for c in comparisons)
if __name__=='__main__':run(*sys.argv[1:])

