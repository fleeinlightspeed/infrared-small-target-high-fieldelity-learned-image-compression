"""Trace each historical policy to its predecessor, labels, chosen action and stopping model."""
from report import ROOT,read,load,save_csv,aligned,compare,vector,ratio
import csv
def data(f):
    with f.open(encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def run():
    out=ROOT/'roi_archive'
    src=ROOT/'assets'
    hist=ROOT.parent/'strategy-review-1228/evidence/roi-dagger30-1228/run1'
    evidence=hist/'report/evidence'
    tra=data(evidence/'training.csv')
    mix=data(evidence/'mix_by_round.csv')
    scores=data(evidence/'scores.csv')
    assert len(tra)==len(mix)==6
    ref=read(src/'roi/receipt.json')
    assert len(ref)==27
    train=read(src/'training_ids.json')
    cfg={k:v['config'] for k,v in ref.items()}
    chosen={k:v['weights']['chosen.pt'] for k,v in ref.items()}
    names=cfg['bc']['train_names'];valid=cfg['align2']['val_names']
    assert len(names)==len(set(names))==563 and len(valid)==len(set(valid))==16
    assert [n for n in train['fit'] if n in names]==names
    test=load('E01','test')[0]
    assert len(set(train['fit']+valid+train['hold']+[r['name'] for r in test]))==583+16+64+664
    stages=[['mainT0','mainT2','mainT4'],['state1','control1'],
            ['aoffline','mild','align1','align2'],['guide1','guide2']]
    for group in stages:
        assert len({ref[k]['weights']['epoch_000.pt'] for k in group})==1
    for k in ('bc','mainT0','mainT2','mainT4','convT2'):
        d=cfg[k]
        assert (d['train_edits'],d.get('stops',d.get('train_stop')))==(10597,247)
    for k in ('control1','state1'):assert cfg[k]['start']==chosen['mainT2']
    for k in ('state1','mild','align1','guide1'):assert cfg[k]['rounds']==cfg['align2']['rounds'][:1]
    assert cfg['guide2']['rounds']==cfg['align2']['rounds']
    assert cfg['stop']['base']==chosen['align2'] and cfg['stopA']['base']==chosen['aoffline']
    phases=[]
    for k,d in cfg.items():
        if 'train_names' in d:assert d['train_names']==names
        if 'val_names' in d:assert d['val_names']==valid
        if 'labels' in d and k!='bc':
            assert d['labels']==cfg['align2']['labels'] and d['offline']==10844
            assert d['args']['mass']==1 and d['args']['temperature']==2
        args=d.get('args',d)
        phases.append(dict(tag=k,epochs=args['epochs'],used=ref[k]['chosen']['epoch'],seed=args['seed'],
             batch=args.get('batch'),lr=args.get('lr'),names=len(d['train_names']) if 'train_names' in d else d.get('images'),
             student_states=d.get('student_states'),aggregate=args.get('aggregate',False),labels=d.get('labels'),
             init=d.get('start',d.get('base')),file_sha=chosen[k]))
    for p in (src/'recovered/roi-random-grpo-1228/primary').glob('*/action/config.json'):
        d=read(p); assert d['names']==names
        assert set(read(p.parents[1]/'criterion.json')['val'])==set(valid+train['hold'])
    print('27 configs, train 563 of 583, missing',len(set(train['fit'])-set(names)),'validation',len(valid))
    last='align2';demo=10844;num=0;visits=0;used=0;steps=0;uniq=0;rounds=[];rows=[]
    test_rows=read(hist/'test/rows.json')
    table={k:[t for t in test_rows if t['method']==k] for k in set(t['method'] for t in test_rows)}
    aligned(table['L'],test,True)
    comparisons=[]
    for n,(t,m) in enumerate(zip(tra,mix),1):
        k='R%02d'%n
        assert t['model']==m['model']==k
        a=k+'action';s=k+'stop';d=cfg[a];b=cfg[s]
        assert d['start']==chosen[last] and b['base']==chosen[a] and chosen[s]==t['sha256']
        assert d['rounds'][:-1]==rounds and len(d['rounds'])==n
        rounds=d['rounds']
        j=d['args']; count=int(t['selected']);N=int(t['visited']);visits+=N
        assert abs(count-.30*N)<=1 and j['aggregate'] and j['seed']==1729+n and j['batch']==24
        assert j['lr']==.0012 and j['epochs']==(12 if n<=3 else 30)
        num+=count
        uniq+=count-int(t['repeats_this_round'])
        assert num==d['student_states']==int(t['aggregate'])==int(m['student'])
        assert uniq==int(t['unique']) and visits==int(t['cumulative_visited'])
        assert d['per_epoch']==int(t['states_per_epoch'])==demo+num==int(m['combined'])
        assert abs(100*num/(demo+num)-float(t['student_pct_per_epoch']))<1e-6
        cuts=[ref[tag]['chosen']['epoch'] for tag in (a,s)]
        assert cuts==[int(t[f'used_{u}_epoch']) for u in ('action','halt')]
        used+=cuts[0]*int(t['action_steps_per_epoch'])
        steps+=int(t['action_steps_per_epoch'])*j['epochs']+int(t['halt_steps_per_epoch'])*60
        assert used==int(t['inherited_action_steps']) and steps==int(t['cumulative_updates'])
        h=dict(upstream=last,model=k,visited=N,relabelled=count,cumulative=num,distinct=uniq,
              duplicates=num-uniq,share=100*num/(demo+num),late=int(m['student_late']),
              action_epochs=j['epochs'],action_chosen=cuts[0],stop_chosen=cuts[1],
              action_retained=used,total_steps=steps)
        for cap in (8,32):
            sub=next(x for x in scores if x['model']==k and x['split']=='hold' and int(x['cap'])==cap)
            h[f'hold_{cap}']=float(sub['gain_db'])
            if k in ('R05','R06'):
                pol=table[f'{k}_{cap}'];control=table['P_'+str(cap)]
                r=compare(control,pol)
                assert all(i['size']<=b0['size'] for i,b0 in zip(pol,test))
                match=next(x for x in scores if x['model']==k and x['split']=='test' and int(x['cap'])==cap)
                gain=ratio(vector(test).sum(),vector(pol).sum())
                assert abs(gain-float(match['gain_db']))<1e-8
                comparisons.append(dict(method=k,cap=cap,gain=gain,**r))
                print(k,cap,'vs P {delta:+.4f} [{lo:+.4f},{hi:+.4f}]'.format(**r))
        rows.append(h);last=a
    print(rows[-1])
    save_csv(out/'sources.csv',phases)
    save_csv(out/'relabel.csv',rows)
    save_csv(out/'relabel_test.csv',comparisons)
if __name__=='__main__':run()
