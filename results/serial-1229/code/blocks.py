"""Audit de novo block training against all completed historical epochs."""
from pathlib import Path
import sys,numpy as np
from report import ROOT,read,save_csv,load,aligned,compare
from check_legacy import hashfile
def audit(arm,oldid):
    old=ROOT.parent/'r4-block-grpo'/oldid
    if oldid=='A3': old=ROOT/'assets/history/r4-block-grpo-1228/A3'
    d=ROOT/'runs'/arm/'fit'
    oldcfg=read(old/'config.json');cfg=read(d/'config.json')
    assert all(cfg[k]==oldcfg[k] for k in ('seed','arm','method','gamma','group','batch','lr','block','one','planned','hold','job','frozen'))
    h=read(d/'history.json')
    base,anchor=load('E00','hold')
    rows=[]
    for j,r in enumerate(read(old/'history.json')):
        assert r['epoch']==j
        assert hashfile(old/r['checkpoint'])==r['digest']
        ss=read(old/('hold-%02d.json'%j))
        aligned(base,ss)
        assert all(x['L_sha']==b['sha'] and x['L_size']==b['size']>=x['size'] for b,x in zip(base,ss))
        c=compare(anchor,ss)
        assert abs(r['validation']['gain']-compare(base,ss)['delta'])<1e-6
        match=None;gain=None;ident=None
        if j<len(h):
            n=read(d/('hold-%02d.json'%j))
            assert hashfile(d/h[j]['checkpoint'])==h[j]['digest']
            match=h[j]['digest']==r['digest']
            gain=h[j]['validation']['gain']
            ident=compare(ss,n)['identical']
            if j==len(h)-1:
                aligned(n,load(arm,'hold')[1],True)
        rows.append(dict(arm=arm,source=oldid,epoch=j,old_gain=r['validation']['gain'],match=match,
                         new_gain=gain,file_matches=ident,**c))
    save_csv(d/'reproduction.csv',rows)
    print(oldid,'old epochs',len(rows)-1,'old peak after training',max(r['old_gain'] for r in rows[1:]),
          'same checkpoints',sum(r['match'] is True for r in rows),'of',len(h),
          'file matches',[r['file_matches'] for r in rows[:len(h)]])
if __name__=='__main__':audit(*sys.argv[1:])

