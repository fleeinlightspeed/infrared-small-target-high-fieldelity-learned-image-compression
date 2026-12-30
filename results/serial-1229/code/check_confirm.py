"""Check the saved lock, date, actor and code identities for a confirmation."""
from report import ROOT,read,load,aligned,save_csv
from check_legacy import hashfile
from datetime import datetime,timezone
import sys
def audit(arm):
    f=read(ROOT/'assets'/(arm+'-frozen.json'))
    source=ROOT/'runs'/f['source']
    c=ROOT/'runs'/arm
    assert datetime.fromisoformat(f['date'])<datetime.fromisoformat((c/'start').read_text().strip().replace('Z','+00:00'))
    assert all(read(c/p)==q for p,q in [('manifest.json',f['manifest']),('suite.json',f['jobs'])])
    assert read(source/'manifest.json')==f['manifest']
    schedule=read(source/'suite.json');schedule[0]['name']=arm
    assert schedule==f['jobs']
    x,y=read(source/'condition.json'),read(c/'condition.json')
    assert x['code']==y['code']==f['source_code']
    assert y['lock']==f['lock']==hashfile(c/'manifest.json')+':'+hashfile(c/'suite.json')
    assert set(t for t in x if x[t]!=y[t])=={'split','lock','suite'}
    assert x['split']=='hold' and y['split']=='test'
    r=read(c/'test/config.json')
    assert r['fast'] and r['config']==f['manifest'] and r['jobs']==f['jobs']
    base=load(arm,'test')[0]
    aligned(base,load('E01','test')[0],True)
    split=read(ROOT/'assets/training_ids.json')
    assert not set(row['name'] for row in base).intersection(split['fit']+split['hold'])
    print(arm,f['source'],'lock, frozen code, time and test IDs verified',len(base))
    return dict(arm=arm,source=f['source'],freeze=f['date'],start=(c/'start').read_text().strip(),test=len(base),lock=f['lock'])
if __name__=='__main__':
    if len(sys.argv)>1:
        for s in sys.argv[1:]:audit(s)
    else:
        locks=sorted((ROOT/'assets').glob('*-frozen.json'))
        save_csv(ROOT/'confirmations.csv',[audit(x.name.split('-')[0]) for x in locks])

