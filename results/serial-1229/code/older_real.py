"""Rebuild one Saturday arm. Compare actual primary packets and evaluate only after decoding."""
import json,sys,torch,numpy as np
from pathlib import Path
from residual_data import DEVICE,HERE,Images,Model,Coder,sha,sequence,luma,now,memory_bound
from plain_edit import edit
from score import Labels,rows_csv
def read(p):
    return json.loads(p.read_text())

@torch.no_grad()
def replay(tag,size,old,dst):
    is_A=tag.startswith('A')
    assert tag in ['Aone_Sharp','Aone_Feed','Aone_Unit','A5_gao','TPair16','TPair32','TLongZ','TControl18']
    assert DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled()
    memory_bound()
    codec=Model('A' if is_A else 'L')
    cd=Coder(codec);db=Images()
    packets=dst/"packets";packets.mkdir()
    data=[];gray=[];tick=now();records=old/'runs'/tag/'packets'
    for i,name in enumerate(sequence('test')[:size]):
        x,c,b=db.read([name]);stem=name[:-4]
        key=stem+'_z+0.json'
        extra={}
        if tag.startswith('Aone'):
            t0=now()
            q,r=edit(codec,x,c,b,tag.split('_')[1])
            t1=now()
            buf=cd.encode(q,r)
            extra.update(action_s=t1-t0,encode_s=now()-t1)
        else:
            path=HERE/'runs'/tag/'packets'
            info=read(path/key)
            t=info['trial'][0]
            assert len(info['trial'])==1
            buf=(path/t['stream']).read_bytes()
            assert info['name']==name and sha(buf)==t['sha']
            extra.update(generated_base=info['base']['sha'])
            if not is_A:
                tr=info['trace']
                assert len(buf)<=info['base']['size'] and tr['measured']==1+sum(q['searched']+1 for q in tr['trajectory'])
                extra.update(search_s=t['time'],search_rounds=len(tr['trajectory']),measured=tr['measured'],
                             tries=tr['tries'],net_edits=tr['edits'],selected_round=tr['step'])
            else:extra.update(optimization_s=t['time'],packing_s=t['packtime'])
            (packets/('%04d.json'%i)).write_text(json.dumps(info,ensure_ascii=False)+'\n')
        file=packets/("%04d.pkt"%i)
        file.write_bytes(buf)
        assert buf==file.read_bytes()
        buf=file.read_bytes()
        rq,rr,rec,dy,zidx=cd.decode(buf)
        if tag.startswith('Aone'):assert torch.equal(rq,q) and torch.equal(rr,r)
        assert cd.encode(rq,rr,dy,zidx)==buf
        a=luma(rec)[0,0].cpu().numpy()
        data.append(dict(method=tag,name=name,sha=sha(buf),bytes=len(buf),luma_sha=sha(a.tobytes()),**extra))
        gray.append((luma(x)[0,0].cpu().numpy(),a))
        if i%96==0 or i==size-1: print('decoded',tag,i+1,size,round(now()-tick,1),flush=True)
    labels=Labels()
    for j,(row,(x,y)) in enumerate(zip(data,gray)):
        key=row['name'][:-4]+'_z+0.json'
        prev=read(records/key)
        assert prev['name']==row['name'] and len(prev['trial'])==1
        tr=prev['trial'][0]
        if is_A:
            ref=(HERE/'runs/originalA/packets'/(row['name'][:-4]+'.bin')).read_bytes()
            assert sha(ref)==prev['base']['sha'] and len(ref)==prev['base']['size']
        if 'generated_base' in row:
            assert row['generated_base']==prev['base']['sha']
        if not is_A:
            info=read(packets/('%04d.json'%j))
            cur=info['trace']['trajectory'];last=prev['trace']['trajectory']
            count=next((j for j,(a,b) in enumerate(zip(cur,last)) if a!=b),min(len(cur),len(last)))
            row.update(trace_match=cur==last,matched_prefix=count,old_rounds=len(last))
        gt=labels.get(row['name'])
        err=(x.astype(float)-y.astype(float))**2
        row.update(match=row['sha']==tr['sha'],old_sha=tr['sha'],old_bytes=tr['size'],
                  base_sha=prev['base']['sha'],base_bytes=prev['base']['size'],
                  pts=int(gt.sum()),sse=float(err[gt].sum()),bg=float(err[~gt].sum()))
    rows_csv(dst/'labels.csv',data)
    print(tag,'packet matches',sum(int(a['match']) for a in data),size)
if __name__=='__main__':
    replay(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]))
