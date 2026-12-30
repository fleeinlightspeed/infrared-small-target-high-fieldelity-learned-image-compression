"""One predeclared fit; no tuning. Re-evaluate a saved fit with --replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from response_policy import ResponseActor

SEED = 122843
EPOCHS = 40
EPS = 1e-4


def mapped(row):
    a = row['choice']
    if a<0:
        return 0
    hit = ((row['keys']==row['zkeys'][a]).all(-1) & row['valid']).nonzero().flatten()
    assert len(hit)<=1
    return int(hit[0])+1 if len(hit) else -1


def batches(samples):
    return [r for im in samples for r in im['rows']]


def fit(rows):
    # Rows missing a teacher action are censored explicitly, never treated as NO_OP.
    kept = [r for r in rows if mapped(r)>=0]
    if not kept or not any(mapped(r)>0 for r in kept):
        raise ValueError('No mapped edit supervision; stop at coverage audit')
    x = torch.stack([r['x'] for r in kept])
    mask = torch.stack([r['valid'] for r in kept])
    y = torch.tensor([mapped(r) for r in kept])
    net = ResponseActor()
    assert sum(p.numel() for p in net.parameters()) == 8498
    opt = torch.optim.AdamW(net.parameters(),lr=0.002,weight_decay=.001)
    losses = []
    for _ in range(EPOCHS):
        total = 0.
        for b in torch.randperm(len(y)).split(32):
            logits = net(x[b],mask[b])
            loss = F.cross_entropy(logits,y[b])
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            opt.step()
            total += float(loss.detach())*len(b)
        losses.append(total/len(y))
    return net.eval(),dict(seed=SEED,epochs=EPOCHS,kept=len(y),total=len(rows),no_op=int((y==0).sum()),losses=losses)


def ranks(x):
    vals,inv,n = np.unique(x,return_inverse=True,return_counts=True)
    return (n.cumsum()-.5*n)[inv]


def spearman(x,y):
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        return None
    return float(np.corrcoef(ranks(x),ranks(y))[0,1])


def teacher(r,im):
    js = r['zval'][:,0].tolist()
    a = r['choice']
    best = int(np.argmin(js))
    assert (best if js[best]<r['last']-EPS else -1)==a
    # Deduplicate teacher actions before comparing best and second best.
    unique = {}
    for k,j in zip(r['zkeys'].tolist(),js):
        if k[1]:
            unique[tuple(k)] = min(j,unique.get(tuple(k),np.inf))
    options = sorted([*unique.values(),r['last']])
    hit = mapped(r)
    key = r['zkeys'][a].tolist() if a>=0 else [-1,0]
    present = (r['keys'][r['valid'],0]==key[0]).any().item()
    gain = r['last']-options[0]
    row = dict(name=im['name'],fold=im['fold'],step=r['step'],stall=r['stall'],
               n_valid=int(r['valid'].sum()),z_unique=len(unique),edit=int(a>=0),
               z_id=key[0],direction=key[1],mapped=hit,
               match=int(hit>0),flip=int(hit<0 and present),missing=int(hit<0 and not present),
               gap=options[1]-options[0] if len(options)>1 else None,z_gain=gain)
    if a>=0:
        row.update(gap_relative=row['gap']/gain,
                   near5=sum(j<=options[0]+.05*gain for j in unique.values()),
                   near10=sum(j<=options[0]+.10*gain for j in unique.values()))
    return row


@torch.no_grad()
def evaluate(data,net):
    result=[]
    for im in data:
        last,stall = 0.,0
        for r in im['rows']:
            assert last==r['last'] and stall==r['stall']
            if r['choice']>=0:
                last = r['zval'][r['choice'],0].item()
                stall = 0
            else:
                stall += 1
            row = teacher(r,im)
            result.append(row)
            mask = r['valid']
            logits = net(r['x'][None],mask[None])[0].double().numpy()
            good = np.r_[True,mask.numpy()]
            assert np.isfinite(logits[good]).all()
            controls = {'student':logits,'proxy':np.r_[0.,-r['rule'].double().numpy()]}
            target = row['mapped']
            actions = np.flatnonzero(good)
            if 'truth' in r:
                # Scores in full-image SSE + bit-penalty units, relative to current Z parent.
                value = np.r_[0.,r['last']-r['truth'][:,0].double().numpy()]
                assert np.isfinite(value[actions]).all()
                optimum = float(value[actions].max())
                row.update(oracle=optimum,union_best=max(optimum,row['z_gain']),
                           uncovered_gain=max(0.,row['z_gain']-optimum),
                           extra_gain=max(0.,optimum-row['z_gain']),
                           random_gain=float(np.mean(value[actions])),
                           random_top1=1/len(actions) if target>=0 else 0.)
                if target>0:
                    assert abs(value[target]-row['z_gain']) < 1e-4
            for tag,score in controls.items():
                order = actions[np.argsort(-score[actions],kind='stable')]
                j = int(order[0])
                position = np.flatnonzero(order==target)
                rank = int(position[0])+1 if len(position) else 0
                row.update({tag+'_top1':int(rank==1),tag+'_top5':int(0<rank<=5),
                            tag+'_rank':rank,tag+'_pass':int(j==0),tag+'_choice':j})
                if 'truth' not in r:
                    continue
                vals = value[actions[1:]]
                scores = score[actions[1:]]
                u,v = np.triu_indices(len(vals),1)
                dv = vals[u]-vals[v]
                ds = scores[u]-scores[v]
                use = np.abs(dv)>EPS
                pair = float(np.mean(.5+.5*np.sign((dv*ds)[use]))) if use.any() else None
                row.update({tag+'_gain':float(value[j]),tag+'_regret':optimum-float(value[j]),
                            tag+'_harm':int(value[j]<-EPS),tag+'_rho':spearman(scores,vals),
                            tag+'_pair':pair,tag+'_opt':int(value[j]>=optimum-EPS),
                            tag+'_opt5':int(value[order[:5]].max()>=optimum-EPS),
                            tag+'_best5':float(max(0.,value[order[:5]].max()))})
    return result


def mean(v):
    return float(np.mean(v)) if len(v) else None


def summary(rows):
    ed = [r for r in rows if r['edit']]
    hit = [r for r in ed if r['match']]
    nop = [r for r in rows if not r['edit']]
    s = dict(n=len(rows),images=len(set(r['name'] for r in rows)),edits=len(ed),no_op=len(nop),
             covered=len(hit),flip=sum(r['flip'] for r in ed),missing=sum(r['missing'] for r in ed))
    if ed:
        s.update(coverage=len(hit)/len(ed),median_gap=float(np.median([r['gap'] for r in ed])),
                 median_relative=float(np.median([r['gap_relative'] for r in ed])),
                 close5=mean([r['near5']>=2 for r in ed]),close10=mean([r['near10']>=2 for r in ed]))
    for k in ['student','proxy']:
        for label,data in [('all',rows),('edit',ed),('matched',hit),('nop',nop)]:
            for m in ['top1','top5','pass']:
                s[f'{k}_{label}_{m}'] = mean([r[f'{k}_{m}'] for r in data])
    if rows and 'oracle' in rows[0]:
        fields = ['z_gain','oracle','union_best','extra_gain','uncovered_gain','random_gain','random_top1']
        for k in ['student','proxy']:
            fields += [k+'_'+m for m in ('gain','regret','harm','rho','pair','opt','opt5','best5')]
        for key in fields:
            s[key] = mean([r[key] for r in rows if r[key] is not None])
        s['random_regret'] = s['oracle']-s['random_gain']
        if s['oracle']>0:
            for k in ['student','proxy','random']:
                s[k+'_capture'] = s[k+'_gain']/s['oracle']
    return s


def report(rows):
    metrics = {}
    for fold in ('fit','hold'):
        part = [r for r in rows if r['fold']==fold]
        metrics[fold] = summary(part)
        for lo,hi in [(0,1),(0,4),(4,8),(8,16)]:
            metrics[f'{fold}_{lo+1}-{hi}'] = summary([r for r in part if lo<=r['step']<hi])
    by_image = []
    for name in dict.fromkeys(r['name'] for r in rows if r['fold']=='hold'):
        by_image.append(dict(name=name,**summary([r for r in rows if r['name']==name])))
    if not by_image:
        raise ValueError('No holdout states')
    rng = np.random.default_rng(SEED)
    idx = rng.integers(len(by_image),size=(5000,len(by_image)))
    for k in ['student_gain','proxy_gain','random_gain','student_rho','proxy_rho','student_pair',
              'student_regret','proxy_regret','student_all_top1','proxy_all_top1']:
        values = [r[k] for r in by_image]
        if None not in values:
            a = np.array(values)
            metrics['macro_'+k] = [float(a.mean()),*np.quantile(a[idx].mean(1),[.025,.975]).tolist()]
    for baseline in ('random','proxy'):
        diff = np.array([r['student_gain']-r[baseline+'_gain'] for r in by_image])
        metrics['delta_v_'+baseline] = dict(mean=float(diff.mean()),win=int((diff>0).sum()),
             interval=np.quantile(diff[idx].mean(1),[.025,.975]).tolist())
    return metrics,by_image


def write_table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--replay',type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    info = json.loads((args.source/'plan.json').read_text())
    names = info['names']
    assert [f for f,_ in names]==['fit']*16+['hold']*8
    assert len(set(n for f,n in names))==24 and not info['full_cap']
    data,hashes = [],{}
    for i,(fold,name) in enumerate(names):
        path = args.source/f'{i:02}.pt'
        item = torch.load(path,map_location='cpu',weights_only=True)
        assert item['name']==name and item['fold']==fold and len(item['rows'])<=16
        assert item['bytes']<=item['base_bytes'] and item['tries']<=12
        assert all(('truth' in r)==(fold=='hold') for r in item['rows'])
        data.append(item)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.out.mkdir(exist_ok=False,parents=True)
    if args.replay:
        net = ResponseActor()
        net.load_state_dict(torch.load(args.replay/'student.pt',map_location='cpu',weights_only=True))
        net.eval()
        log = json.loads((args.replay/'fit.json').read_text())
    else:
        net,log = fit(batches(data[:16]))
        torch.save(net.state_dict(),args.out/'student.pt')
    rows = evaluate(data,net)
    summary_doc,by_image = report(rows)
    for key,obj in [('summary',summary_doc),('fit',log),('digests',hashes)]:
        (args.out/(key+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    write_table(args.out/'states.csv',rows)
    write_table(args.out/'hold.csv',by_image)
    write_table(args.out/'images.csv',[{k:v for k,v in s.items() if k!='rows'} for s in data])
    print(json.dumps({k:summary_doc[k] for k in ('fit','hold','delta_v_random','delta_v_proxy')},indent=2))


if __name__=='__main__':
    main()
