"""Check Z labels and early parent identity. The rollout scorer never touches this archive."""
from report import ROOT,read,save_csv,load
import json,sys,torch,numpy as np
from collections import Counter
from check_legacy import hashfile
def get(k):
    return torch.load(ROOT.parent/'z-pilot/result/raw'/f'{k:02d}.pt',map_location='cpu',weights_only=True)
def act(row,kind):
    j=row['choice']
    return None if j<0 else row['zkeys'][j].tolist()
def collect():
    samples=[]; allrows=[]
    l,z=load('Z02','hold')
    for i in range(24):
        ex=get(i);hold=i>=16
        s=ex['rows']
        pos=[];stay=0;seen=set();repeated=0
        if hold:
            b,y=l[i-16],z[i-16]
            assert ex['name']==b['name']==y['name']
            assert ex['base_bytes']==b['size'] and ex['sha256']==y['sha'] and ex['bytes']==y['size']
            assert ex['final_step']+1==y['step'] and ex['tries']==y['tries']
        for t,row in enumerate(s):
            assert row['step']==t
            j=row['choice'];zv=row['zval']
            k=int(zv[:,0].argmin())
            assert j==(k if float(zv[k,0])<row['last']-1.e-4 else -1)
            y=act(row,'z')
            if y is None:
                stay+=1
                index=0
            else:
                repeated+=int(y[0] in seen)
                seen.add(y[0])
                match=((row['keys']==row['zkeys'][j]).all(-1)&row['valid']).nonzero().flatten()
                index=int(match[0])+1 if len(match) else -1
            pos.append(index)
            allrows.append(dict(image=ex['name'],fold=ex['fold'],t=t+1,action=j,label=index,real_candidates=len(zv),
                                student_candidates=int(row['valid'].sum()),change=row['last']-float(zv[j,0]) if j>=0 else 0.))
        samples.append(dict(name=ex['name'],fold=ex['fold'],parents=len(s),mapped=sum(j>=0 for j in pos),
                            stall=stay,repeats=repeated,extra=ex['extra'],sha=ex['sha256'],
                            matched_64=hold,tries=ex['tries'],selected_step=ex['final_step']+1))
    save_csv(ROOT/'z_teacher_rows.csv',allrows);save_csv(ROOT/'z_teacher_names.csv',samples)
    for block in [samples[:16],samples[16:]]:
        print(block[0]['fold'],{k:sum(v[k] for v in block) for k in ['parents','mapped','stall','repeats','extra','matched_64']})
def closed(arm,kind):
    fixed=read(ROOT/'zfits'/kind/'fixed.json')
    config=read(ROOT/'runs'/arm/'external.json')
    assert config['files'][config['weights']]==hashfile(ROOT/'zfits'/kind/'student.pt')
    l,r=load(arm,'hold')
    out=[]
    for i in range(8):
        sample=get(16+i)
        assert sample['name']==r[i]['name']
        actions=r[i]['actions'];s=sample['rows']
        votes=[q for q in fixed if q['name']==sample['name']]
        common=0;match=0
        for t,(a,obs) in enumerate(zip(actions,s)):
            j=votes[t]['choice']
            guess=obs['keys'][j-1].tolist() if j else None
            common+=1
            match+=int(a==guess)
            if a!=act(obs,'z'):break
        out.append(dict(arm=arm,kind=kind,name=r[i]['name'],first_state_ok=match>=1,common=common,same_actions=match,
                        n_actions=len(actions),full_history=len(s),on_path=r[i]['on_path']))
        assert match==common,(arm,r[i]['name'],common,match)
    (ROOT/'runs'/arm/'parent_check.json').write_text(json.dumps(out,indent=1))
    rows=[r for p in sorted((ROOT/'runs').glob('*/parent_check.json')) for r in read(p)]
    save_csv(ROOT/'z_shared_parents.csv',rows)
    print(arm,'matched initial parents',sum(r['common'] for r in out),'of 128, other parents are outside the verified common prefix')
if __name__=='__main__':
    if len(sys.argv)==1:collect()
    else:closed(*sys.argv[1:])
