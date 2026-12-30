"""Audit all available checkpoints against the original log, not only winners."""
from pathlib import Path
from collections import Counter
import sys,json,hashlib
from report import ROOT,read,save_csv
def logs(folder):
    return [json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(arm,original):
    old=ROOT.parent/'strategy-review-1228/evidence'/original
    if not old.is_dir(): old=ROOT/"assets/history"/original
    new=ROOT/'runs'/arm/'fit'
    ref={(t['stage'],t['epoch']):t for t in logs(old)}
    x=read(old/'config.json');y=read(new/'config.json')
    assert x['fit']==y['fit'] and x['hold']==y['hold']
    if 'files' in x: assert x['files']==y['files']
    cfg={k:[v,y['args'].get(k)] for k,v in x['args'].items() if v!=y['args'].get(k)}
    rows=[]
    for record in logs(new):
        stage=record['stage'];ep=record['epoch']
        sha=record.get('sha',record.get('sha256'))
        if not sha: continue
        assert hashfile(new/('%s_%03d.pt'%(stage,ep)))==sha
        compare=ref.get((stage,ep))
        if not compare: continue
        orig=compare.get('sha',compare.get('sha256'))
        rows.append(dict(arm=arm,original=original,stage=stage,epoch=ep,same=sha==orig,
                         score=record['score'],ref_score=compare['score'],absdiff=abs(record['score']-compare['score']),
                         chosen=record['best'],ref_chosen=compare['best'],sha=sha,ref_sha=orig,seconds=record['seconds']))
    save_csv(new/'reproduction.csv',rows)
    (new/'settings_diff.json').write_text(json.dumps(cfg,indent=1))
    for k in dict.fromkeys(z['stage'] for z in rows):
        g=[z for z in rows if z['stage']==k]
        print(k,'sha',sum(r['same'] for r in g),'of',len(g),'max abs err',max(z['absdiff'] for z in g),
              'peak',max(g,key=lambda v:v['score'])['epoch'],'seconds',g[-1]['seconds'])
    print('differences',cfg)
if __name__=='__main__':
    audit(*sys.argv[1:])

