"""Keep strict tensor discrepancy visible and test its effect on decisions."""
import json,torch
from report import ROOT,load,read,aligned,save_csv
from upstream_check import contents,digest
from collections import Counter
def run():
    new=ROOT/'runs/Z15/fit';old=ROOT.parent/'z-split/joint'
    c=read(new.parent/'z_joint_checked.json')
    params=read(ROOT/'runs/Z15H/external.json')
    assert c['split_trainable']==591362
    for k in ('actor.pt','split.pt'):
        assert params['files']['z-split-1228/joint/'+k]==digest(old/k)
    a,b=[contents(folder/'trace.pt') for folder in [new,old]]
    assert (a['root/mined']==b['root/mined']).all()
    assert a['root/mined'].numel()==40*223
    same_argmax=int((a['root/scores'].argmax(-1)==b['root/scores'].argmax(-1)).sum())
    pm=[(t['file'],max(t['mismatches'].values(),default=0.)) for t in c['outputs']]
    l,x=load('Z15','hold');y,z=load('Z15H','hold')
    aligned(l,y,True)
    rows=[]
    for oldrow,newrow in zip(z,x):
        d={k:oldrow[k]==newrow[k] for k in ('actions','sha','trial_sizes','luma_sha','sse','chosen_depth','reason','passes')}
        rows.append(dict(name=newrow['name'],**d))
    save_csv(ROOT/'z_joint_delivery.csv',rows)
    m=dict(new='Z15',archive='Z15H',max_tensor_error=dict(pm),identical_mined=40*223,
           identical_train_argmax=same_argmax,identical={k:sum(t[k] for t in rows) for k in d})
    (ROOT/'z_joint_numerics.json').write_text(json.dumps(m,indent=1))
    print('mined',40*223,'argmax',same_argmax,'files',m['identical'])
if __name__=='__main__':run()

