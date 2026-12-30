"""Verify all pre-existing holds against their 38 frozen confirmations locally. No evaluation."""
import json,hashlib,shlex
from pathlib import Path
from report import ROOT,save_csv,read
from confirm_effects import testid
from check_legacy import hashfile
def digest(obj):
    return hashlib.sha256((json.dumps(obj,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode()).hexdigest()
def work():
    index=[]
    for p in sorted((ROOT/'assets').glob('*-frozen.json')):
        f=read(p)
        code=f['source_code'];old=f['source'];arm=f['arm']
        assert arm==testid(old) and p.stem==arm+'-frozen'
        g=ROOT/'runs'/old
        m=read(g/'manifest.json');s=read(g/'suite.json');d=read(g/'condition.json')
        assert m==f['manifest'] and code==d['code'] and len(s)==1
        assert d['suite']==digest(s) and d['manifest']==digest(m)
        for key,val in code.items():
            file=ROOT/'code'/key if key=='evaluate.py' else ROOT/'encoder/src'/key
            assert hashfile(file)==val
        assert s[0]['name']==old and s[0]['observation']=='zero'
        s[0]['name']=arm
        assert s==f['jobs'] and f['lock']==digest(m)+':'+digest(s)
        assert shlex.split(f['args'])[-4:]==['--split','test','--lock',f['lock']]
        j=s[0];spec=next(q for q in m if q['name']==j['policy'])
        for dic,keys in [(j,['predictor','refiner']),(spec,['templates','weights','world_weights'])]:
            for key in keys:
                if key not in dic:continue
                val=dic[key]
                paths=[ROOT.parent/val,ROOT/'assets/history'/val,ROOT.parent/'reduced-followup'/val.partition('/')[2]]
                expected=dic['sha256' if key=='predictor' else key+'_sha256']
                file=next((q for q in paths if q.is_file() and hashfile(q)==expected),None)
                assert file,(arm,key,val)
                index.append(dict(arm=arm,source=old,frozen=f['date'],role=key,relative=val,
                   sha256=expected,local=str(file.relative_to(ROOT.parent)),lock=f['lock']))
    assert len({r['arm'] for r in index})==38
    save_csv(ROOT/'locked_inputs.csv',index)
    print('38 locked,',len(index),'references,',len(set(r['sha256'] for r in index)),'weight assets')
if __name__=='__main__':work()
