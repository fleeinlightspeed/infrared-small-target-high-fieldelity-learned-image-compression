"""Distinguish attempted modifications, length fallback and actual gain.

Only reads completed, verified first-generation and ROI jobs. Never assigns a
quality to rejected files. Tests group identities against the delivered frames.
"""
from report import ROOT,read,save_csv,aligned,load,compare,vector,ratio
from collections import Counter
import numpy as np

def one(k,base):
    path=ROOT/'runs'/k
    d=read(path/'hold/verified.json');m=d['metrics']
    l,y=load(k,'hold')
    aligned(l,base,True)
    assert all(r['reconstructions']==0 for r in y)
    count=Counter(r['reason'] for r in y)
    assert set(count)<={'unchanged','bytes','accepted'}
    assert m['L_equal']==64-count['accepted'] and m['byte_returns']==count['bytes']
    excess=[];deltas=[]
    for a,b in zip(l,y):
        same=b['reason']!='accepted'
        if b['reason']=='unchanged':
            assert 'trial_bytes' not in b and not b['attempted']
        else:
            q=b['trial_bytes']-a['size']
            assert b['attempted']>0 and (q>0)==same
            deltas.append(q)
            if same:excess.append(q)
        assert b['planned']==b['attempted']
        if same:
            assert all(a[f]==b[f] for f in ('sha','luma_sha','size','sse','bg','edits'))
        else:assert b['edits']==b['attempted'] and b['size']==b['trial_bytes']
    ref,cur=vector(l),vector(y);mask=np.array([r['reason']=='accepted' for r in y])
    # Both metrics are measured on the same decoded image. pred_sse is
    # measured over the detector mask, not a proxy's estimated improvement.
    p,q=vector(l,'pred_sse'),vector(y,'pred_sse')
    assert np.isfinite(p+q).all() and (p[~mask]==q[~mask]).all()
    c=compare(l,y)
    assert abs(c['delta']-m['gain'])<1.e-9
    assert sum(cur[~mask])==sum(ref[~mask])
    # Exact partition of baseline SSE and the change in aggregate SSE.
    share=sum(ref[mask])/sum(ref)
    frac=(sum(ref[mask])-sum(cur[mask]))/sum(ref[mask]) if sum(ref[mask]) else 0.
    assert abs(share*frac-(1-10**(-m['gain']/10.)))<1.e-9
    return dict(arm=k,parent=m['parent'],gain=m['gain'],lo=c['lo'],hi=c['hi'],
        win=c['win'],tie=c['tie'],loss=c['loss'],no_edit=count['unchanged'],
        trial=len(deltas),over=count['bytes'],accepted=count['accepted'],
        accepted_L_sse_pct=100*share,accepted_sse_drop_pct=100*frac,
        net_sse_drop_pct=100*share*frac,over_1byte=sum(v==1 for v in excess),
        over_median=np.median(excess) if excess else None,over_max=max(excess,default=None),
        trial_avg_B_delta=np.mean(deltas) if deltas else None,
        average_planned=np.mean(vector(y,'planned')),average_kept=m['edits'],
        ms=m['ms'],reconstructions=m['max_synth'],
        measured_detector_db=ratio(p.sum(),q.sum()),
        gt_lost_detector_lost=sum((cur>ref)&(q>p)),gt_lost_detector_won=sum((cur>ref)&(q<p)),
        gt_won_detector_lost=sum((cur<ref)&(q>p)),gt_won_detector_won=sum((cur<ref)&(q<p)),
        added_gt_sse=sum(np.maximum(cur-ref,0.)),removed_gt_sse=sum(np.maximum(ref-cur,0.)))
def main():
    base=load('E00','hold')[0]
    rows=[]
    for f in sorted((ROOT/'runs').glob('*/external.json')):
        p=f.parent;k=p.name
        if not (p/'hold/verified.json').is_file():continue
        cfg=read(f)
        sources=[j.split('/')[-1] for j in cfg['files']]
        if cfg.get('kind') in ('parallel','static','seq') or 'roi_eval.py' in sources:
            rows.append(one(k,base))
    save_csv(ROOT/'student_delivery.csv',rows)
    print(len(rows),'arms checked')
    for r in rows[-4:]:
        print('{arm}: {no_edit} idle {over} over ({over_1byte} by 1B) {accepted} delivered, {accepted_L_sse_pct:.2f}% of L SSE, drop inside delivered {accepted_sse_drop_pct:+.2f}%, {net_sse_drop_pct:+.2f}% net'.format(**r))
if __name__=='__main__':main()
