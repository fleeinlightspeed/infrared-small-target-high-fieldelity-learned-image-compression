"""Validate ROI lineage, original sampler settings, common checkpoint hashes and selections."""
from pathlib import Path
import json,sys,re,hashlib
from report import ROOT,read,save_csv
from check_legacy import hashfile
def flatten(x,prefix=''):
    if isinstance(x,dict):
        return {u:v for key,a in x.items() for u,v in flatten(a,prefix+key+'.').items()}
    if isinstance(x,list):
        if len(x)>8:return {prefix[:-1]:dict(items=len(x),sha=hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest())}
        return {prefix[:-1]:x}
    return {prefix[:-1]:x}

def verify(arm,name):
    refs=read(ROOT/'assets/roi/receipt.json')
    dst=ROOT/'runs'/arm
    if re.fullmatch('R0[1-6]',name):
        mappings=[(name+s,dst/s) for s in ('action','stop')]
    elif 'T' in name:
        mappings=[(name,dst/'fit'/name[-2:])]
    else:
        mappings=[(name,dst/'fit')]
    out={}
    for key,path in mappings:
        r=refs[key]
        before=flatten(r['config'])
        after=flatten(read(path/'config.json'))
        changes={k:[before.get(k),after.get(k)] for k in sorted(before.keys()|after.keys()) if before.get(k)!=after.get(k)}
        weights={p.name:hashfile(p) for p in sorted(path.glob('*.pt'))}
        checks=[dict(key=k,new=weights.get(k),ref=v,same=weights.get(k)==v) for k,v in r['weights'].items()]
        chosen=read(path/'chosen.json')
        n=sum(int(c['same']) for c in checks)
        out[key]=dict(arm=arm,archive=r['path'],selected=chosen['epoch'],reference=r['chosen']['epoch'],
                       chosen_same=weights['chosen.pt']==r['weights']['chosen.pt'],reference_files=len(checks),
                       identical=n,checks=checks,changes=changes)
        print(key,'epochs',chosen['epoch'],r['chosen']['epoch'],'weights',n,'/',len(checks),
              'chosen',out[key]['chosen_same'],'changed fields',','.join(changes))
        if n!=len(checks):
            print([r['key'] for r in checks if not r['same']][:8])
    (dst/'roi_check.json').write_text(json.dumps(out,indent=1))
    records=[]
    for f in sorted((ROOT/'runs').glob('*/roi_check.json')):
        for name,doc in read(f).items():
            row=dict(name=name,**{k:v for k,v in doc.items() if k not in ('checks','changes')})
            row['changed_fields']=' '.join(doc['changes'])
            records.append(row)
    save_csv(ROOT/'roi_check.csv',records)
if __name__=='__main__': verify(*sys.argv[1:])
