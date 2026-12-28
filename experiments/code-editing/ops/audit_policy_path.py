"""Re-encode every prefix *after* an ordinary validation run to explain decisions.

The diagnostic files never enter the encoder. This is an expensive offline
illustration, not part of deployment or the reported running times.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import regions
from base import Model, sha
from edit_world import weighted
from pack import Coder
from policy_data import label, partitions, train_images, train_labels
from policy_metrics import check_frame
from response_codec import encode_policy
from response_infer import load_policy
from response_train import Reward
from search import luma
from search_student import State
from seq_reinforce import estimated_bits


def db(before, after, smooth=0.):
    return 10*math.log10((before+smooth)/(after+smooth))


def utility(start, now, steps, rule):
    """The log-gain objective evaluated with real frames and a fixed L origin."""
    quality = rule.gt_mix*db(start['target'],now['target'],1.)
    quality += (1-rule.gt_mix)*db(start['proxy'],now['proxy'],1.)
    loss = -db(start['background'],now['background'],1.)
    quality -= rule.bg_weight*max(0., loss-rule.bg_tolerance)
    debt = max(0.,now['actual_estimate']+rule.reserve)
    score = quality-rule.rate_weight*(debt-rule.reserve)-rule.step_cost*steps
    risk = rule.fail_weight*max(0.,quality)*min(1.,debt/8.)
    return score,risk


@torch.no_grad()
def replay(model,coder,s,z,h,gt,reference,encoded,rule):
    packet,transmitted,info,history = encoded
    q = s.q.contiguous().clone()
    assert len(history)==info['path_edits'] and len(history)<=32
    assert len(set(move['position'] for move in history))==len(history)
    n = int((transmitted!=q).sum().item())
    assert n==(info['attempted'] if info['reason']=='accepted' else 0)
    initial_bits = estimated_bits(model.net,s)
    masks = regions(s)
    rows = []
    for t,m in enumerate([{}]+history):
        if t:
            i = m['position']
            assert abs(m['delta'])==1
            q.view(-1)[i] += m['delta']
            m.update(channel=i//256,y=i//16%16,x=i%16)
        frame = coder.encode(q,z)
        if t==n:
            assert frame==packet and q.equal(transmitted)
        if t==0:
            assert frame==reference
        rec = check_frame(coder,frame,q,z)
        err = (luma(rec).double()-luma(s.image).double()).square()
        region = (masks*err[:,None]).sum((2,3))[0]
        mu,sd,_ = model.net.tca(h,q)
        bits = estimated_bits(model.net,s._replace(q=q,mu=mu,sigma=sd))
        row = dict(step=t,selected=t==n,sent=n,reason=info['reason'],
                   target=float(err[gt[:,0]].sum()),background=float(err[~gt[:,0]].sum()),
                   proxy=float(weighted(region)),bytes=len(frame),extra_bytes=len(frame)-len(reference),
                   actual_estimate=float(bits-initial_bits),sha256=sha(frame),**m)
        if not t:
            row.update(segment=0,predicted_energy=row['proxy'],predicted_bits=0.)
        base = rows[0] if t else row
        score, risk = utility(base,row,t,rule)
        row.update(target_db=db(base['target'],row['target']),
                   background_db=db(base['background'],row['background']),
                   predicted_proxy_db=db(base['proxy'],max(1.e-6,row['predicted_energy']),1.),
                   observed_proxy_db=db(base['proxy'],row['proxy'],1.),
                   posthoc_score=score,posthoc_risk=risk,
                   posthoc_increment=score-(rows[-1]['posthoc_score'] if t else 0.))
        rows.append(row)
    return rows


@torch.no_grad()
def run(args):
    split = partitions()
    allowed = set(split['val']+split['train'][583:])
    assert set(args.images)<=allowed and not set(args.images)&set(split['test'])
    assert len(set(args.images))==len(args.images)
    model = Model('L')
    coder = Coder(model)
    db_images = train_images()
    policies = {k:load_policy(args.config,k,root=Path('.')) for k in args.methods}
    labels = train_labels(args.masks)
    out = []
    for name in args.images:
        x,c,b = db_images.read([name])
        y,z = model.enc(x,b)
        q,z = y.round(),z.round()
        base = coder.encode(q,z)
        zh = z+model.med
        net = model.net
        h = torch.cat((net.h_mean_s(zh),net.h_scale_s(zh)),dim=1)
        mu,sd,_ = net.tca(h,q)
        s = State(y,q,mu,sd,x,c,b)
        original = args.expected.parent/(args.expected.name+('_val' if name in split['val'] else '_hold'))
        packets = {}
        for key,(actor,opts,templates) in policies.items():
            history = []
            packet,chosen,info = encode_policy(model,coder,s,z,h,base,actor,opts,
                                                templates=templates,path_log=history)
            # Require identical packets from the original evaluation without tracing.
            path = original/'frames'/(Path(name).stem+'_'+key+'.flx')
            assert packet==path.read_bytes()
            packets[key] = (packet,chosen,info,history)
        gt = label(labels,name)
        for key,encoded in packets.items():
            path = replay(model,coder,s,z,h,gt,base,encoded,Reward())
            final, = [row for row in path if row['selected']]
            print(name,key,len(path)-1,final['step'],round(final['target_db'],4),
                  final['extra_bytes'],flush=True)
            out.extend(dict(name=name,method=key,**row) for row in path)
    args.out.mkdir(exist_ok=False)
    with (args.out/'path.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in out for k in row)),
                                lineterminator='\n')
        writer.writeheader()
        writer.writerows(out)
    meta = dict(vars(args),objective=vars(Reward()),config_sha256=sha(args.config.read_bytes()),
                script=sha(Path(__file__).read_bytes()))
    (args.out/'meta.json').write_text(json.dumps(meta,indent=2,default=str))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--images',nargs='+',required=True)
    p.add_argument('--methods',nargs='+',required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--expected',type=Path,required=True,help='Prefix for the matched val and hold runs')
    run(p.parse_args())
