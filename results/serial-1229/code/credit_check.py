"""Recompute historical group advantages and compare to freshly generated samples."""
import json,sys,hashlib
import numpy as np
from report import ROOT,read,save_csv
def norm(x,m):
    n=np.maximum(m.sum(-1,keepdims=True),1)
    u=np.where(m,x,0).sum(-1,keepdims=True)/n
    d=np.where(m,x-u,0)
    return d/np.maximum(np.sqrt((d*d).sum(-1,keepdims=True)/n),1e-6)
def check(arm,original):
    top=ROOT.parent/'r4-block-grpo'
    old=top/original if original!='A3' else ROOT/'assets/history/r4-block-grpo-1228/A3'
    new=ROOT/'runs'/arm/'fit'
    cfg=read(old/'config.json')
    table=[]
    for ep,r in enumerate(read(old/'history.json')):
        if ep==0:continue
        p='groups-%02d.jsonl'%ep
        first=(old/p).read_bytes()
        other=(new/p).read_bytes() if (new/p).exists() else None
        rows=[json.loads(line) for line in first.splitlines()]
        assert len(rows)==r['groups']==583
        u=read(old/('updates-%02d.json'%ep))
        assert len(u)==r['updates']
        order=[(x['name'],x['requested'],x['seed']) for x in rows]
        assert sorted(x[0] for x in order)==sorted(cfg['planned'])
        assert sum(x['trials'] for x in rows)==r['trial_files']
        assert sum(x['real_states'] for x in rows)==r['real_states']
        err=0
        for x in rows:
            rew=np.array(x['rewards'])
            act=np.array(x['reached'],dtype=bool)
            assert len(x['bytes_sent'])==8 and max(x['bytes_sent'])<=x['bytes_L']
            d=np.array([cfg['gamma']**i for i in range(len(rew))])[:,None]
            raw=(d*rew).sum(0)
            ad=(d*norm(rew,act)).sum(0) if original=='A2' else norm(raw,act[0])
            err=max(err,float(np.max(abs(ad-x['advantages']))),float(np.max(abs(raw-x['rtg']))))
        assert err<1.e-6,err
        if other is not None:
            data=[json.loads(line) for line in other.splitlines()]
            assert [(x['name'],x['requested'],x['seed']) for x in data]==order
        table.append(dict(source=original,arm=arm,epoch=ep,groups=len(rows),updates=len(u),
            trials=r['trial_files'],real_states=r['real_states'],max_error=err,
            match=first==other if other is not None else None,
            schedule=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
            gain=r['validation']['gain'],seconds=r['epoch_seconds']))
    save_csv(new/'credit.csv',table)
    print(original,'groups',sum(t['groups'] for t in table),'max error',max(t['max_error'] for t in table),
          'exact trajectory logs',sum(t['match'] is True for t in table))
if __name__=='__main__':check(*sys.argv[1:])

