"""Independent CPU audit of all sampled teacher queries and student checkpoints."""
import argparse
import json
import random
from pathlib import Path

import torch
from markov import from_checkpoint
from targets import scene_input
from labels import FROZEN_SHA, digest
from audit_endpoints import selection


def read(path):
    return json.loads(path.read_text())


def verify_initialization(root):
    previous=root/'parent/R.pt'
    full=root/'parent/P.pt'
    report=[]
    for i,epochs in enumerate(read(root/'protocol.json')['action_epochs'],1):
        folder=root/f'R{i:02d}'
        init=folder/'action/epoch_000.pt'
        cfg=read(folder/'action/config.json')
        assert cfg['start']==digest(previous) and cfg['args']['epochs']==epochs
        old,base,zero=[torch.load(f,weights_only=True,map_location='cpu')
                       for f in (previous,full,init)]
        assert zero['arch']==old['arch'] and zero['epoch']==0
        assert set(zero['weights'])==set(old['weights'])
        for key,tensor in zero['weights'].items():
            assert tensor.equal(old['weights'][key]) and tensor.equal(base['weights']['base.'+key])
        trainable=sum(v.numel() for k,v in zero['weights'].items() if k!='kernel')
        assert trainable==cfg['trainable']==1995 and cfg['offline']==10844
        report.append(dict(round=i,source_epoch=old['epoch'],source=digest(previous),
                           previous_policy=digest(full),initial=digest(init),
                           exact_tensors=len(zero['weights']),learned=trainable,
                           fixed=zero['weights']['kernel'].numel(),original=cfg['offline'],
                           aggregated=cfg['student_states'],total=cfg['per_epoch'],
                           epochs=epochs,initial_lr=cfg['args']['lr']))
        previous=folder/'action/chosen.pt'
        full=folder/'stop/chosen.pt'
    (root/'initialization.json').write_text(json.dumps(report,indent=2))
    return report


def verify_visits(folder, i, student, reference, seen):
    data = folder/'visits'
    done, meta, plan = (read(data/(k+'.json')) for k in ('complete','manifest','plan'))
    assert digest(data/'manifest.json') == done['manifest']
    assert digest(data/'plan.json') == done['plan']
    assert meta['config'] == FROZEN_SHA and meta['groups'] == ['fit']
    assert plan['student'] == meta['student'] == digest(student)
    assert meta['seed'] == plan['seed'] == 30100+i
    names = meta['names']
    assert len(names) == 563 and set(names) == {k for k,v in reference.items()
                                             if v['group']=='fit' and v['moves']}
    assert names == list(plan['paths'])
    decisions = [(n,t) for n in names for t in range(32) if t <= len(plan['paths'][n])]
    k = (3*len(decisions)+5)//10
    chosen = set(random.Random(meta['seed']).sample(decisions, k))
    assert len(chosen) == plan['selected'] == k and plan['visited'] == len(decisions)
    labels = torch.load(folder/'labels.pt', weights_only=True, map_location='cpu')
    assert digest(folder/'labels.pt') == (folder/'pack.ok').read_text().strip()
    assert set(labels) == set(names)
    stats = dict(states=0,origins=0,stops=0,sampled_stop=0,matches=0,
                 matches_after_first=0,off_path=0)
    additional = dict(late=0,novel=0,novel_noninitial=0,repeated=0,
                      stopped_and_teacher_stop=0,teacher_support=0,selected_to_move=0,
                      beyond_teacher=0,different_shared=0,same_noninitial=0,order_only=0,
                      all_visited_different=0,all_visited_past_end=0,all_visited_shared=0)
    for name in names:
        r = labels[name]
        path = r['path']
        assert name == r['name'] and r['group']=='fit' and r['student']==plan['student']
        assert r['cap']==32 and path==plan['paths'][name]
        assert len({a for a,d in path}) == len(path) <= 32
        assert all(0<=a<81920 and abs(d)==1 for a,d in path)
        teacher = reference[name]['moves']
        assert len({i for i,d in teacher})==len(teacher) and all(abs(d)==1 for i,d in teacher)
        # An address may only be edited once. Signed sets identify Qt exactly,
        # and equal tensors necessarily occur at the same number of edits.
        for u in range(1,min(32,len(path)+1)):
            if u>len(teacher):
                additional['all_visited_past_end']+=1
            else:
                additional['all_visited_shared']+=1
                additional['all_visited_different']+=int(sorted(path[:u])!=sorted(teacher[:u]))
        times = [t for t in range(32) if (name,t) in chosen]
        assert times==r['times']==plan['times'][name]
        if 0 in times:
            assert r['check']['same'] and r['check']['support'] and r['check']['max_abs']<.005
        for j,t in enumerate(times):
            stats['states']+=1
            stats['origins']+=int(t==0)
            different=sorted(path[:t])!=sorted(teacher[:t])
            stats['off_path']+=int(different)
            if t>len(teacher):
                additional['beyond_teacher']+=1
            elif t and different:
                additional['different_shared']+=1
            elif t:
                additional['same_noninitial']+=1
                additional['order_only']+=int(path[:t]!=teacher[:t])
            additional['late']+=int(t>=16)
            key = (name,tuple(sorted(map(tuple,path[:t]))))
            additional['novel']+=int(key not in seen)
            additional['novel_noninitial']+=int(t>0 and key not in seen)
            additional['repeated']+=int(key in seen)
            seen.add(key)
            z,ids = r['logits'][j],r['ids'][j]
            assert z.shape==ids.shape==(72,) and (z.isfinite()|z.isneginf()).all()
            valid = ids[z.isfinite()].tolist()
            assert all(0<=a<163840 for a in valid)
            active = {a//2 for a in valid}
            assert len(active)==len(valid) and active.isdisjoint(a%256*320+a//256 for a,d in path[:t])
            stop = bool(r['stop'][j])
            assert r['stop_logit'][j].isfinite() and stop==bool(r['stop_logit'][j]>=z.max())
            stats['stops']+=int(stop)
            ended = t==len(path)
            stats['sampled_stop']+=int(ended)
            if ended:
                hit = stop
                additional['stopped_and_teacher_stop']+=int(stop)
            else:
                a,d = path[t]
                pred = a%256*640+a//256*2+int(d>0)
                hit = not stop and int(ids[z.argmax()])==pred
                additional['teacher_support']+=int(pred in valid)
                additional['selected_to_move']+=1
            stats['matches']+=int(hit)
            stats['matches_after_first']+=int(hit and t>0)
    expected = done['totals']['fit']
    assert all(expected[n]==v for n,v in stats.items())
    assert stats['states']==k
    assert stats['off_path']==additional['beyond_teacher']+additional['different_shared']
    assert stats['off_path']+stats['origins']+additional['same_noninitial']==k
    assert additional['all_visited_shared']+additional['all_visited_past_end']+len(names)==len(decisions)
    assert expected['moves'] == sum(map(len,plan['paths'].values()))
    assert expected['student_stop']+expected['moves']==len(decisions)
    # The preceding round's base actor was independently run in batches of
    # eight, before fitting its stop head. Predict the stop on those paths
    # and compare to this round's single-image deployment rollouts.
    parent = folder.parent/('parent' if i==1 else f'R{i-1:02d}')
    file = parent/'endpoints/fit.pt'
    assert digest(file)==read(parent/'endpoints/complete.json')['fit']['sha']
    base_paths = torch.load(file,weights_only=True,map_location='cpu')
    assert base_paths['names']==names
    policy=from_checkpoint(student)
    with torch.inference_mode():
        decision=policy.head(base_paths['input'])
        lengths=torch.minimum(base_paths['length'],torch.where(decision>=0,torch.arange(32),32).amin(1))
    additional['path_replay_differences']=[name for j,name in enumerate(names)
        if base_paths['moves'][j,:int(lengths[j])].tolist()!=plan['paths'][name]]
    return dict(**expected, **additional)


@torch.inference_mode()
def verify_endpoints(folder, base, policy, names, rows, tag):
    meta = read(folder/'endpoints/manifest.json')
    done = read(folder/'endpoints/complete.json')
    assert meta['student']==digest(base) and meta['config']==FROZEN_SHA
    result = {}
    for group in ('fit','val'):
        file = folder/'endpoints'/(group+'.pt')
        assert digest(file) == done[group]['sha']
        record = torch.load(file,weights_only=True,map_location='cpu')
        assert record['names']==names[group]
        lengths = record['length']
        halted = (policy.head(record['input'])>=0)
        steps = torch.minimum(lengths,torch.where(halted,torch.arange(32),32).amin(1))
        assert lengths.equal(record['moves'][:,:,1].ne(0).sum(1))
        for j,n in enumerate(record['names']):
            target = selection(int(lengths[j]),meta['points'],record['errors'][j],record['bits'][j])
            assert target == int(record['target'][j])
            if group=='val':
                assert record['moves'][j,:steps[j]].tolist()==rows[n,tag+'_32']['action_list']
        result[group+'_stop'] = dict(images=len(steps),target=float(record['target'].float().mean()),
            predicted=float(steps.float().mean()),earlier=int((steps<record['target']).sum()),
            later=int((steps>record['target']).sum()),stopped_at_start=int(steps.eq(0).sum()),
            mean_absolute_error=float((steps-record['target']).abs().float().mean()))
    return result


@torch.inference_mode()
def audit(root, replay):
    torch.set_num_threads(2)
    protocol = read(root/'protocol.json')
    if 'earlier_protocol' in protocol:
        assert digest(root/'protocol12.json')==protocol['earlier_protocol']
        assert read(root/'protocol12.json')['script']==digest(root/'run_fraction12.py')
        assert protocol['action_epochs']==[12,12,12,30,30,30]
        original=read(root/'before_change.json')
        assert len(original)==3
        for old,new in zip(original,read(root/'rounds.json')):
            assert all(old[k]==new[k] for k in old)
    prior = root/'parent/P.pt'
    action = root/'parent/R.pt'
    assert digest(prior)==protocol['parent'] and digest(action)==protocol['parent_action']
    first = from_checkpoint(prior)
    frozen = first.base.kernel
    assert all(v.equal(first.base.state_dict()[k]) for k,v in from_checkpoint(action).state_dict().items())
    ref = read(root/'encoded/labels.json')
    seen, counts, hashes = set(), [], []
    cumulative = 0
    for i, row in enumerate(read(root/'rounds.json'),1):
        tag = f'R{i:02d}'
        folder = root/tag
        record = verify_visits(folder, i, prior, ref, seen)
        assert all(row[k]==v for k,v in record.items() if k in row)
        cumulative += record['selected']
        hashes.append(digest(folder/'visits/manifest.json'))
        configs = {k: read(folder/k/'config.json') for k in ('action','stop')}
        ac, sc = configs['action'], configs['stop']
        assert ac['rounds']==hashes and ac['start']==digest(action) and ac['args']['aggregate']
        assert ac['student_states']==cumulative==row['cumulative']
        assert ac['offline']==10844 and ac['per_epoch']==10844+cumulative==row['per_epoch']
        assert ac['train_names']==sc['train_names'] and ac['val_names']==sc['val_names']
        assert set(ac['train_names'])=={n for n,v in ref.items() if v['group']=='fit' and v['moves']}
        assert set(ac['val_names'])=={n for n,v in ref.items() if v['group']=='val'}
        assert set(ac['train_names']).isdisjoint(ac['val_names'])
        action = folder/'action/chosen.pt'
        prior = folder/'stop/chosen.pt'
        assert digest(prior)==row['checkpoint'] and sc['base']==digest(action)
        epochs_action=protocol['action_epochs'][i-1]
        assert epochs_action==row['action_epochs']==ac['args']['epochs']
        if epochs_action==30:
            for epoch in (12,30):
                checkpoint=torch.load(folder/f'action/epoch_{epoch:03d}.pt',
                                      weights_only=True,map_location='cpu')
                assert checkpoint['epoch']==epoch and checkpoint['arch']==ac['arch']
                assert checkpoint['weights']['kernel'].equal(frozen)
        for sub, epochs in [('action',epochs_action),('stop',60)]:
            train = [json.loads(s) for s in (folder/sub/'progress.jsonl').read_text().splitlines()]
            assert list(range(epochs+1)) == [r['epoch'] for r in train]
            if sub=='action':
                assert all(r['seen']==ac['per_epoch'] for r in train[1:])
                chosen = min(train[1:], key=lambda r:r['expert']['nll'])
            else:
                chosen = min(train[1:], key=lambda r:r['val'])
            assert chosen==read(folder/sub/'chosen.json')
        policy = from_checkpoint(prior)
        assert policy.base.kernel.equal(frozen)
        assert all(v.equal(policy.base.state_dict()[k]) for k,v in from_checkpoint(action).state_dict().items())
        results = {(r['name'],r['method']):r for r in read(folder/'val/rows.json')}
        names = dict(fit=ac['train_names'],val=ac['val_names'])
        stop = verify_endpoints(folder,action,policy,names,results,tag)
        num = hits = 0
        if replay:
            for name in names['val']:
                cache = root/'encoded/val'/Path(name).with_suffix('.pt')
                assert digest(cache)==ref[name]['cache_sha']
                values = torch.load(cache,weights_only=True,map_location='cpu')
                inp = scene_input({k:v[None] for k,v in values.items()},[0])
                for cap in (8,32):
                    q,moves = policy.rollout(inp,cap)
                    path = [[int(m.index),int(m.delta)] for m in moves if m.delta]
                    row_eval = results[name,f'{tag}_{cap}']
                    num+=1
                    hits+=int(path==row_eval['action_list'])
                    assert int(q.ne(inp.q).sum())==len(path)<=cap
        counts.append(dict(round=i,cumulative=cumulative,unique=len(seen),
                            replayed=num,matched=hits,**record,**stop))
        print(tag,record['selected'],'new',record['novel'],'unique',len(seen),
              'CPU/GPU',hits,'/',num,flush=True)
    if len(counts)==protocol['rounds']:
        verify_initialization(root)
        lock=read(root/'frozen_selection.json')
        rows=read(root/'rounds.json')
        assert digest(root/'rounds.json')==lock['results']
        assert digest(root/'protocol.json')==lock['protocol']
        assert lock['primary']==max(rows, key=lambda r:r['val32'])['tag']
        assert lock['final']==rows[-1]['tag']
        assert all(lock['checkpoints'][r['tag']]==r['checkpoint'] for r in rows)
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--skip-replay',action='store_true')
    a=p.parse_args()
    checked=audit(a.root,not a.skip_replay)
    (a.root/'checked.json').write_text(json.dumps(checked,indent=2))
