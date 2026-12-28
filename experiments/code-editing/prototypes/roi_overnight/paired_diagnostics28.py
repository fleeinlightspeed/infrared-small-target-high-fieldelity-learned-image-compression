"""Post-lock paired contrasts across rounds and checkpoint sensitivity.

All rounds are repeated measurements on one fixed set of images. A bootstrap
draw resamples the SAME images for all arms and rounds inside a contrast.
These diagnostics never write to a selection file or train a model.
"""
from pathlib import Path
import argparse
import numpy as np
from shared28 import read
from measure_fraction import values,gain,write_csv,resampling
from stop_effect28 import selected

MATCHED=(('M','N'),('C','N'),('M','C'),('M','W'))


def contrast(items,weights):
    """Average of paired dB differences. Do not pool images across rounds."""
    x,y=map(lambda rows:np.stack(rows,axis=1),zip(*items))
    assert x.shape==y.shape==(weights.shape[1],len(items))
    def db(x,y):
        return 10.*np.log10(x/y)
    effects=db(x.sum(0),y.sum(0))
    boot=db(weights@x,weights@y).mean(1)
    low,high=np.quantile(boot,[.025,.975])
    return dict(rounds=len(items),images=weights.shape[1],mean_db=effects.mean(),
                lo=low,hi=high,wins=int((effects>1.e-10).sum()),
                losses=int((effects< -1.e-10).sum()),
                ties=int((np.abs(effects)<=1.e-10).sum()),
                round_effects=' '.join(f'{s:+.6f}' for s in effects))


def matched(data):
    # Short labels are C, N, M, W. Their suffixes are paired rounds.
    rows=[]
    for k,v in data.items():
        weights=resampling(len(next(iter(v.values()))))
        for a,b in MATCHED:
            ids=sorted(t[1:] for t in v if t.startswith(a) and b+t[1:] in v)
            if not ids:
                continue
            entries=[(v[b+i],v[a+i]) for i in ids]
            rows.append(dict(setting=k,contrast=a+'-'+b,ids=' '.join(ids),
                             **contrast(entries,weights)))
    return rows


def test_contrasts(root,tags):
    data={k:{} for k in ('Best','Last','Stable')}
    names=None
    for t in tags:
        cases=read(root/t/'test/rows.json')
        for label,group in data.items():
            r=[v for v in cases if v['method']==label+'_32']
            if names is None:
                names=[s['name'] for s in r]
            assert len(names)==664 and names==[s['name'] for s in r]
            group[t]=values(r,'sse')
    return matched(data)


def late_contrasts(doc,tags):
    rows=doc['records']
    assert len(rows)==80 and set(tags)<=set(doc['sha'])
    out={}
    for t in doc['starts']:
        out['common_'+str(t)]={a:values([v['common'][str(t)][a]['end'] for v in rows],'sse') for a in tags}
    variants=selected(doc)
    for k in (-4,0,4):
        out['stop_%+d'%k]={a:values(variants[a][k],'sse') for a in tags}
    paired=matched(out)
    # Compare one offset to each arm's normal STOP. These are different
    # paths on different policies, unlike the shared-prefix exercise.
    for k in (-4,4):
        for a in ('C','N','M','W'):
            ids=sorted(t for t in tags if t.startswith(a))
            if not ids:
                continue
            scores=[(out['stop_+0'][t],out['stop_%+d'%k][t]) for t in ids]
            paired.append(dict(setting='offset_vs_normal_%+d'%k,contrast=a,ids=' '.join(t[1:] for t in ids),
                               **contrast(scores,resampling(80))))
    return paired


def resample_epoch(d):
    """Re-select epochs in 10,000 resamples of the 80 validation images.

    Out-of-bag (OOB) evaluation is only within a round. Previous collectors
    and exploratory decisions may already reflect all of these images.
    """
    pick=read(d/'selection.json')
    records=[read(d/'epochs'/f'epoch_{e:03d}.json')['rows'] for e in range(1,31)]
    names=[v['name'] for v in records[0]]
    assert len(names)==80 and all([v['name'] for v in g]==names for g in records)
    base=values(records[0],'base_sse')
    sse=np.stack([values(v,'sse') for v in records]).T
    assert sse.shape==(80,30)
    w=resampling(len(base))
    absent=(w==0).astype(np.float64)
    assert np.min(absent.sum(axis=1))>0
    def gain_table(weights):
        return 10.*np.log10((weights@base)[:,None]/(weights@sse))
    train=gain_table(w)
    held=gain_table(absent)
    def best(tab):
        return tab.argmax(1)
    def stable(tab):
        return np.lib.stride_tricks.sliding_window_view(tab,5,axis=1).mean(-1).argmax(1)+2
    rows=[]
    ix=np.arange(len(w))
    for label,criterion in [('best',best),('stable',stable),('last',lambda x:np.full(len(x),29))]:
        e=int(criterion(gain_table(np.ones((1,len(base)))))[0])
        assert pick[label]==e+1
        epochs=criterion(train)
        freq=np.bincount(epochs,minlength=30)
        insample=train[ix,epochs]
        oob=held[ix,epochs]
        rows.append(dict(group=d.name,criterion=label,full_epoch=e+1,resamples=len(w),
            kept=int(freq[e]),kept_fraction=freq[e]/len(w),mode=int(freq.argmax())+1,
            choices=int((freq>0).sum()),effective_choices=1./np.sum((freq/len(w))**2),
            mean_inbag_db=insample.mean(),mean_oob_db=oob.mean(),mean_gap_db=(insample-oob).mean(),
            mean_oob_vs_last_db=(oob-held[:,-1]).mean(),
            counts=' '.join(map(str,freq))))
    return rows


def summarize(root,tags,out,late=None):
    paired=test_contrasts(root,tags)
    if paired:
        write_csv(out/'paired_rounds.csv',paired)
    batches=[row for tag in tags for row in resample_epoch(root/tag)]
    write_csv(out/'checkpoint_sensitivity.csv',batches)
    if late:
        write_csv(out/'paired_late.csv',late_contrasts(read(root/late),tags))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('evidence',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('tags',nargs='+')
    parser.add_argument('--late')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    summarize(args.evidence,args.tags,args.out,args.late)
