"""Encode modulo records independently of reconstruction. Read GT only after all files are fixed."""
from residual_eval import *
from fold_stream import PROFILE,encode_fold,wrap_fold,parts_fold,restore

def profile():
    cfg=json.loads((ROOT/'fold_fit/fit.json').read_text())
    assert (cfg['fit'],cfg['valid'],cfg['final'])==(500,163,663)
    key=lambda r:(r['model'],r['texture'],r['bits'],r['step'])
    row=cfg['rows'][cfg['selection']]
    assert row==min(cfg['rows'],key=key) and cfg['profile']==PROFILE
    assert all(row[k]==PROFILE[k]for k in ['bits','step','texture'])
    return PROFILE

def primary(split,name):
    mode='test' if split=='ordinary'else 'matched'
    s=name[:-4]
    prior=ROOT/mode
    meta=json.loads((prior/(s+'.json')).read_text())
    assert meta['name']==name
    source=(prior/(s+'_3.bin')).read_bytes()
    raw=unwrap(source)[0]
    assert sha(raw)==meta['reference' if split=='ordinary' else 'base']
    return mode,raw,len(source),meta

@torch.no_grad()
def encode(start,n):
    db=Images();cfg=profile()
    for i,name in enumerate(sequence('test')[start:start+n],start):
        x,c,_=db.read([name])
        orig=luma(x)[0,0].cpu().numpy()
        cue=c[0,0].cpu().numpy().astype(bool)
        side=encode_fold(orig,cue,cfg)
        for split in ['ordinary','matched']:
            mode,base,total,_=primary(split,name)
            path=ROOT/('fold_'+mode)
            path.mkdir(exist_ok=True)
            buf=wrap_fold(base,side)
            assert len(buf)==total and parts_fold(buf)==(base,side)
            f=path/(name[:-4]+'.bin')
            if f.exists():assert f.read_bytes()==buf
            else:
                tmp=f.with_suffix('.writing')
                tmp.write_bytes(buf)
                tmp.replace(f)
            assert parts_fold(f.read_bytes())==(base,side)
            meta=dict(name=name,profile=cfg,reference=sha(base),sha=sha(buf),num=side[-1],side=sha(side))
            f=f.with_suffix('.json')
            if f.exists():assert json.loads(f.read_text())==meta
            else:save_text(f,meta)
        if i%96==0:print('encoded',i+1,name,flush=True)
    print('files fixed without labels or reconstruction',start,n,flush=True)

@torch.no_grad()
def assess_folds(start,n):
    cfg=profile();db=Images();labels=Labels()
    detectors={'msh':Secondary(),'dna':Independent()}
    begin=now()
    for i,name in enumerate(sequence('test')[start:start+n],start):
        x,_,_=db.read([name])
        u=luma(x)[0,0].cpu().numpy()
        gt=labels.get(name);cuts=bounds(gt);s=name[:-4]
        side_ref=None
        for split in ['ordinary','matched']:
            mode,base,total,info=primary(split,name)
            p=ROOT/('fold_'+mode)
            meta=json.loads((p/(s+'.json')).read_text())
            packet=(p/(s+'.bin')).read_bytes()
            rep,side=parts_fold(packet)
            assert rep==base and sha(rep)==meta['reference'] and len(packet)==total
            assert meta['profile']==cfg and meta['name']==name and meta['sha']==sha(packet)
            assert meta['num']==side[-1] and meta['side']==sha(side)
            if side_ref is None:side_ref=side
            else:assert side_ref==side
            path=HERE/'tables/residual664'/('fold_'+split)
            path.mkdir(parents=True,exist_ok=True)
            out=path/(s+'.json')
            if out.exists():
                done=json.loads(out.read_text())
                assert done['name']==name and done['profile']==cfg and done['mode']==mode
                assert all(done[k]['sha']==meta['sha'] for k in ('output','center'))
                continue
            y=np.load(CACHED/mode/(s+'.npy'),allow_pickle=False)
            assert sha(y.tobytes())==info['recon']
            result=dict(name=name,mode=mode,profile=cfg)
            for k in ['output','center']:
                delta,mark=restore(side,y,cfg,plain=k=='center')
                rec=torch_y(np.clip(y+delta,0.,255.))
                result[k]=analyze_view(rec,detectors,meta['sha'],len(packet),gt,u,cuts)
            at=mark.astype(bool)
            result.update(original=as_b64(u[at],'<f4'),before=as_b64(y[at],'<f4'),count=int(at.sum()))
            save_text(out,result)
        if i==start or (i+1)%32==0 or i==start+n-1:print('decoded',i+1,round(now()-begin,3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['encode','evaluate'])
    p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,default=664)
    a=p.parse_args()
    assert torch.are_deterministic_algorithms_enabled() and 0<=a.start<a.start+a.n<=len(sequence('test'))
    if DEVICE=='cuda':memory_bound()
    (encode if a.task=='encode'else assess_folds)(a.start,a.n)
