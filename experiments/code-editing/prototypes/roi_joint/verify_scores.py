"""Independent CPU audit: probabilities and signed action identities across every segment."""
import argparse
from pathlib import Path
import json
import torch
from joint import unpack
from labels import digest, FROZEN_SHA


def stats(rows):
    z=rows.double()
    assert z.ndim==2 and z.shape[1]==72
    out=dict(rows=len(z),median_active=int(z.isfinite().sum(1).median()))
    for temp in [1,2,4]:
        p=(z/temp).softmax(1)
        eff=(-(p*p.clamp_min(1e-100).log()).sum(1)).exp()
        out[str(temp)]=dict(top1=float(p.max(1).values.median()),effective=float(eff.median()),
                            top5=float(p.topk(5,dim=1).values.sum(1).median()))
    return out


def run(folder):
    torch.set_num_threads(2)
    complete=json.loads((folder/'soft/complete.json').read_text())
    labels=folder/'encoded/labels.json'
    assert digest(labels)==complete['labels_sha']
    assert complete['config_sha']==FROZEN_SHA
    ref=json.loads(labels.read_text())
    report={}
    for group in ('fit','val'):
        totals=[];segments=[];action_ids=[]
        files=list((folder/'soft'/group).glob('*.pt'))
        assert len(files)==sum(x['group']==group and bool(x['moves']) for x in ref.values())
        for f in sorted(files):
            entry=torch.load(f,map_location='cpu',weights_only=True)
            assert entry['name']==f.with_suffix('.png').name
            record=ref[entry['name']]
            assert record['group']==group and record['teacher_sha']==entry['teacher_sha']
            z=entry['logits']
            idx=entry['ids'].long()
            assert z.isfinite().any(1).all() and (z.isfinite() | z.isneginf()).all()
            assert idx.min()>=0 and idx.max()<163840
            assert (z.max(1).values>=entry['stop_logits']).all()
            target=idx.gather(1,z.argmax(1,keepdim=True)).flatten()
            assert torch.equal(torch.stack(unpack(target),dim=1),torch.tensor(record['moves']))
            assert len(set((target//2).tolist()))==len(z)
            assert len(z)==len(entry['segment'])
            for t in range(len(z)):
                available=idx[t,z[t].isfinite()]//2
                assert len(available.unique())==len(available)
                assert not torch.isin(target[:t]//2,available).any()
            totals.append(z)
            segments.append(entry['segment'])
            action_ids.append(target)
        all_z=torch.cat(totals)
        seg=torch.cat(segments)
        assert len(all_z)==complete['moves'][group]
        report[group]=dict(images=len(totals),all=stats(all_z),segments={
            int(s):stats(all_z[seg==s]) for s in sorted(seg.unique().tolist())})
        print(group,'rows',len(all_z),report[group]['all'])
    assert not (folder/'soft/hold').exists()
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a.folder),indent=2))
