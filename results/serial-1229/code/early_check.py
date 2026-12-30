"""Check the actual training examples, orders, warm start and execution mode."""
from report import ROOT,read,save_csv,load
from check_legacy import hashfile
from collections import Counter
import random,json,sys,hashlib
def lines(path):return [json.loads(z) for z in path.read_text().splitlines()]
def inspect(k):
    folder=ROOT/'runs'/k;meta=read(folder/'external.json');base,rows=load(k,'hold')
    assert meta['files'][meta['weights']]==hashfile(ROOT.parent/meta['weights'])
    assert all(v['reconstructions']==0 and v['size']<=b['size'] for b,v in zip(base,rows))
    if meta['kind'] in ['parallel','static']:assert all(v['passes']==1 for v in rows)
    else:assert all(1<=v['passes']<=meta['steps'] for v in rows)
    entry=dict(arm=k,decode=meta['kind'],horizon=meta['steps'],force=meta['fixed'],
          fit_images=0,exposures=0,updates=0,label_calls=0,label_actions=0,init=None,label_sha=None,sequence=None,
          train_images_synthesized=0,terminal_encodes=0,elapsed=0,
          gain=read(folder/'hold/verified.json')['metrics']['gain'],
          same=sum(v['sha']==b['sha'] for b,v in zip(base,rows)),passes=sum(v['passes'] for v in rows)/64,
          attempted=sum(v['attempted'] for v in rows)/64,weight=meta['files'][meta['weights']])
    fit=folder/'fit'
    if not fit.exists():return entry
    c=read(fit/'config.json');opt=c['args'];seed=c['seed'];q=read(ROOT/'assets/training_ids.json')
    assert seed==1729 and c['fit']==q['fit'][:64 if opt['pilot'] else 583] and c['hold']==q['hold']
    assert c['fit']==read(ROOT/'assets/recovered/large/split.json')['train'][:len(c['fit'])]
    seq=lines(fit/'order.jsonl');log=lines(fit/'metrics.jsonl')
    assert len(log)==len(seq)==opt['epochs']
    order=list(c['fit']);rng=random.Random(seed)
    if opt['mode']=='continue':
        for _ in range(30):rng.shuffle(order)
    for names in seq:
        rng.shuffle(order)
        assert names==(order[:opt['limit']] if opt['limit'] else order)
    if opt['init']:
        assert c['init']==hashfile(ROOT/'runs/Q02/fit/final.pt')
    if opt['labels']:
        assert c['labels']==hashfile(ROOT/'runs/Q02/fit/labels.pt')
    if opt['mode']=='bc':assert c['labels']==hashfile(fit/'labels.pt')
    assert log[-1]['sha']==entry['weight']
    if opt['mode']!='process':assert log[-1]['updates']==sum(map(len,seq))
    if opt['pilot']:
        import torch
        old=ROOT/'assets/recovered/pilot/student.pt'
        cmp=lambda p:torch.load(p,weights_only=True,map_location='cpu')
        x,y=cmp(fit/'final.pt'),cmp(old)
        delta={tag:float((t-y[tag]).abs().max()) for tag,t in x.items()}
        report=dict(tensors=len(delta),identical=sum(v==0. for v in delta.values()),max_error=max(delta.values()))
        (folder/'pilot.json').write_text(json.dumps(report,indent=1))
        print('pilot old versus new',report)
    entry.update(fit_images=len(c['fit']),exposures=sum(map(len,seq)),updates=log[-1]['updates'],label_calls=c['label_syntheses'],
                 label_actions=c['actions'],init=c['init'],label_sha=c['labels'],sequence=hashfile(fit/'order.jsonl'),
                 train_images_synthesized=log[-1]['reconstructions'],terminal_encodes=log[-1]['terminal_encodes'],elapsed=log[-1]['seconds'])
    return entry
def run(k):
    t=inspect(k)
    (ROOT/'runs'/k/'early_audit.json').write_text(json.dumps(t,indent=1))
    allrows=[read(f) for f in sorted((ROOT/'runs').glob('*/early_audit.json'))]
    save_csv(ROOT/'early_new.csv',allrows)
    for group in [('Q05','Q06','Q07','Q13','Q14'),('Q15','Q16')]:
        assert len({d['sequence'] for d in allrows if d['arm'] in group})<=1
    print(k,'images {fit_images} updates {updates} labels {label_actions} synth {train_images_synthesized}, terminal {terminal_encodes}, passes {passes:.2f}, attempted {attempted:.2f}'.format(**t))
if __name__=='__main__':run(sys.argv[1])
