"""Recheck the full released evidence or an individual completed comparison.

CPU only. Run on an extracted copy of the archive. This verifies saved files
and their measurements, not the original neural codec or bitstream decoding.
A full GPU reproduction requires the private training inputs listed in RUN.md.
"""
import argparse
from pathlib import Path
import math
import sys
from shared28 import HERE,P_SHA,FROZEN_SHA,digest,fix_precision,read,write,stamp
from labels import groups
from audit28 import actions,valid,tested,verify_validation
from analysis28 import summarise
from render28 import render


def inputs(root):
    prior=root/'reference/previous_test.json'
    labels=root/'reference/labels.json'
    checkpoint=root/'reference/P.pt'
    assert digest(checkpoint)==P_SHA
    assert digest(root/'encoded/labels.json')==digest(labels)
    split=groups(root/'large/split.json')
    demo=read(labels)
    fit=[n for n in split['fit'] if demo[n]['moves']]
    val=split['val']+split['hold']
    assert len(fit)==563 and len(val)==80
    order=[r['name'] for r in read(prior) if r['method']=='L']
    assert len(set(order))==len(order)==664
    assert not set(order)&set(val+split['fit'])
    assert val==[v['name'] for v in read(root/'val_P.json')['rows']]
    for name in val:
        label=demo[name]
        assert label['group']==('val' if name in split['val'] else 'hold')
        assert label['cache_sha']==digest(root/'encoded'/label['group']/Path(name).with_suffix('.pt'))
    teachers=root/'code/refs/frozen.json'
    assert digest(teachers)==FROZEN_SHA
    g32=next(row for row in read(teachers) if row['name']=='G32')
    assert g32['config']['steps']==32 and g32['config']['refresh']==8
    return labels,checkpoint,prior,fit,val,order


def source(root,tag,fit,val):
    d=root/tag
    training=read(d/'action/config.json')
    selected=read(d/'criterion.json')
    assert selected['val']==val and fit==training['names']
    for script,sha in selected['hashes'].items():
        assert digest(HERE/script)==sha
    script='history/actor28_initial.py' if tag in ('C01','N01') else 'actor28.py'
    assert training['action_script']==digest(HERE/script)
    if tag[0]!='W':
        sampling=read(d/'visits/manifest.json')
        assert digest(HERE/('visits28.py' if tag=='C01' else 'sample28.py'))==sampling['code']
        assert sampling['config']==FROZEN_SHA
        assert digest(HERE.parent/'roi_markov/collect.py')==sampling['teacher_code']


def check_rl(root,order):
    d=root/'grpo'
    decision=read(d/'selection.json')
    winner=read(root/'rl_seed.json')['seed']
    lock=read(d/'evaluation_lock.json')
    assert lock['weights']['Imit']==winner['sha']==decision['seed']
    assert lock['weights']['Grpo']==decision['best']['sha']
    if 'End' in lock['weights']:
        assert lock['weights']['End']==decision['last']['sha']
    for key,h in lock['weights'].items():
        if key=='Imit':
            continue
        record=decision['best' if key=='Grpo' else 'last']
        ref=read(d/record['trial']/f"validation_{record['block']:04d}.json")
        doc=read(d/'verify'/(key+'.json'))
        assert doc['roundtrip'] and ref['rows']==doc['rows'] and ref['stats']==doc['stats']
        for r in doc['rows']:
            file=d/'verify'/key/Path(r['name']).with_suffix('.flx')
            assert digest(file)==r['sha'] and file.stat().st_size==r['size']
    assert read(d/'test/config.json')['names']==order
    for p in sorted(d.glob('*/config.json')):
        cfg=read(p)
        assert cfg['kl_penalty']==0 and cfg['reward']['process']>0
        assert not cfg['test_access'] and cfg['teacher'] is None
        for file,sha in cfg['code'].items():
            candidates=[HERE/file,*list((HERE/'history').glob('*/'+file))]
            assert any(f.is_file() and digest(f)==sha for f in candidates),(file,sha)
    replay=d/'encoder_check.json'
    if replay.is_file():
        doc=read(replay)
        assert doc['exact']==664 and doc['model']==lock['weights']['Grpo']
        rows=[r for r in read(d/'test/rows.json') if r['method']=='Grpo_32']
        assert [r['sha'] for r in rows]==[r['sha'] for r in doc['records']]


def run(root,output,tags=None,late=None):
    assert __debug__,'Use standard Python without -O'
    fix_precision()
    all_results=not tags
    if all_results:
        tags=[v['group'] for v in read(root/'rl_seed.json')['choices']]
    assert len(tags)==len(set(tags)) and tags
    labels,model,prior,fit,val,order=inputs(root)
    count=0
    attempts=0
    initial={}
    for tag in tags:
        source(root,tag,fit,val)
        d=root/tag
        proof=actions(d,labels,model)
        if tag[0]!='W':
            assert initial.setdefault(tag[1:],proof['init'])==proof['init']
        valid(d,True)
        rows,metrics=tested(d,prior)
        assert [r['name'] for r in rows['L']]==order
        assert len(rows)==4 and len(metrics)==3
        count+=sum(len(items) for items in rows.values())
        attempts+=proof['exposure']
    assert len(set(initial.values()))==len(initial)
    if all_results:
        import audit_grpo28
        check_rl(root,order)
        trials=[p.parent.name for p in sorted((root/'grpo').glob('*/config.json'))]
        audit_grpo28.run(root,trials,output)
        import grpo_detail28
        grpo_detail28.summarize(root,output)
        from compare_modules28 import summarize as modules
        for info in sorted((root/'grpo').glob('modules*.json')):
            label=info.stem.partition('_')[2] or None
            modules(root,output,label)
        if (root/'grpo/timing.json').is_file():
            from timing28 import summarize as encoder_timing
            encoder_timing(root,output)
        count+=len(read(root/'grpo/test/rows.json'))
        late=late or 'late.json'
    if late:
        info=read(root/late)
        assert set(tags)<=set(info['sha'])
        assert digest(HERE/'late28.py')==info['script']
        if 'chunks' in info:
            for file,sha in info['chunks'].items():
                assert digest(root/file)==sha
    summarise(root,tags,output,late,True,all_results)
    if all_results:
        import digest28
        digest28.markdown(root,output)
    render(root,output,output/'report.html')
    receipt=dict(groups=tags,fit=len(fit),validation=len(val),test=len(order),
                 action_epochs=30*len(tags),action_samples=attempts,
                 full_test_flx1=count,report=digest(output/'report.html'),grpo=all_results)
    write(output/'checked.json',receipt)
    stamp('RECHECK_OK',receipt)
    return receipt


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--groups',nargs='+')
    ap.add_argument('--late')
    a=ap.parse_args()
    run(a.root,a.output,a.groups,a.late)
