"""One historical A family at a time. Rebuild the payload and decode the received frame."""
import sys
from residual_data import (HERE, ROOT, DEVICE, Images, sequence, Model, Coder, now, luma,
                           synth, pack_side, wrap, unwrap, sha, memory_bound)
from price_side import round_outside
from block_stream import attach,separate,block_side
from fold_stream import PROFILE,encode_fold,wrap_fold,parts_fold,restore
from residual_net import load_filter
from score import Labels,rows_csv
import json,numpy as np,torch
from pathlib import Path

def read(p):
    return json.loads(p.read_text())
def tensor(a):
    return torch.as_tensor(a,dtype=torch.float32,device=DEVICE)[None,None]

@torch.no_grad()
def run(label,folder):
    memory_bound()
    assert DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled()
    assert label in 'A One Three Guided Blind Block Fold Center Slim Aligned AlignedNet BudgetBlock BudgetCenter BudgetFold'.split()
    matched=label in {'Slim','Aligned','AlignedNet'} or label.startswith('Budget')
    kind=label.removeprefix('Budget')
    rate=read(ROOT/'calibration/fit.json')['width'] if matched else 0
    filt=load_filter(ROOT/'filter/epoch_100.pt',DEVICE) if label in {'Guided','Blind','AlignedNet'} else None
    limit=read(ROOT/'block_fit/fit.json')['limit'] if kind=='Block' else None
    if kind in {'Fold','Center'}:
        assert PROFILE==read(ROOT/'fold_fit/fit.json')['profile']
    model=Model('A'); codec=Coder(model); db=Images()
    records=[]; fixed=[]
    packets=folder/"packets";packets.mkdir()
    tick=now()
    for i,name in enumerate(sequence('test')):
        x,c,b=db.read([name])
        orig=luma(x)[0,0].cpu().numpy()
        mask=c[0,0].cpu().numpy().astype(bool)
        lat,z=model.enc(x,b)
        q=round_outside(lat,c,rate) if matched else lat.round()
        r=z.round()
        base=codec.encode(q,r)
        if kind in {'A','Blind','Slim'}:
            pkt=base
        elif kind in {'Fold','Center'}:
            pkt=wrap_fold(base,encode_fold(orig,mask,PROFILE))
        else:
            # The encoder requires synthesis only for residual side information.
            first=luma(synth(model,q,r))[0,0].cpu().numpy()
            if kind=='Block':
                pkt=attach(base,block_side(orig-first,mask,limit))
            else:
                k=1 if kind=='One' else 3
                pkt=wrap(base,pack_side(orig-first,mask,k),k)
        file=packets/("%04d.pkt"%i)
        file.write_bytes(pkt)
        buf=file.read_bytes()
        assert pkt==buf
        if kind in {'A','Blind','Slim'}:
            raw=buf
        elif kind in {'Fold','Center'}:
            raw,encoded=parts_fold(buf)
        elif kind=='Block':
            raw,delta,marks=separate(buf)
        else:
            raw,delta,marks=unwrap(buf)
        rq,rr,decoded,dy,step=codec.decode(raw)
        assert raw==base and dy==1. and step==0 and torch.equal(q,rq) and torch.equal(r,rr)
        y=luma(decoded)[0,0].cpu().numpy()
        if kind in {'A','Slim'}:
            rec=y
        elif kind=='Blind':
            rec=filt(tensor(y))[0,0].cpu().numpy()
        else:
            if kind in {'Fold','Center'}:
                delta,marks=restore(encoded,y,PROFILE,plain=kind=='Center')
            if kind in {'AlignedNet','Guided'}:
                pred=filt(tensor(y),tensor(delta),tensor(marks))
            else:
                pred=(tensor(y)+tensor(delta)).clamp(0,255)
            rec=pred[0,0].cpu().numpy()
        assert rec.dtype==np.float32 and np.isfinite(rec).all()
        records.append(dict(name=name,label=label,sha=sha(buf),luma_sha=sha(rec.tobytes()),bytes=len(buf),primary=len(raw)))
        fixed.append((orig,rec))
        if i%96==0 or i==663:
            print(label,i+1,name,round(now()-tick,3),flush=True)
    assert len(records)==664
    # Use labels only after both the transmitted stream and the output have been fixed for every image.
    gt=Labels()
    for row,(orig,rec) in zip(records,fixed):
        mask=gt.get(row['name'])
        err=(orig.astype('f8')-rec.astype('f8'))**2
        row.update(target_px=int(mask.sum()),target_sse=float(err[mask].sum()),bg_sse=float(err[~mask].sum()))
    rows_csv(folder/'side.csv',records)
    print(label,len(records),sum(r['bytes'] for r in records),sum(r['target_sse'] for r in records))
if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]))
