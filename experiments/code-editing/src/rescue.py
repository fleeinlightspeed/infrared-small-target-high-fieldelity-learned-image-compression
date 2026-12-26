"""Supplement the search region only. The starting FLX1 frame always uses MSHNet alone."""
from joint import Joint
from pack_run import *
from fit import store_numpy
from rescue_hints import supplemental,expanded,seq,datafile

def target(split):
    assert split in ('train','test')
    return HERE/'runs'/('Rescue_'+split)

def hints(split):
    all_names=seq(split)
    rows=json.loads(datafile(split).read_text())
    assert list(rows)==all_names
    return rows

def original(split):
    return HERE/'runs'/('TrPair32'if split=='train'else 'TPair32')/'packets'

def component(row,c,b):
    v=np.zeros((256,256),bool)
    v.flat[row['secondary']]=True
    assert sha(np.flatnonzero(v).astype('<i4').tobytes())==row['sha']
    b0=b[0,0].bool().cpu().numpy()
    more,n=supplemental(v,b0)
    assert np.flatnonzero(more).tolist()==row['extra'] and row['components']==n
    u,h=expanded(c[0,0].bool().cpu().numpy(),b0,more)
    assert int(u.sum())==row['core_count']and int(h.sum())==row['box_count']
    return tuple(torch.from_numpy(s).to(DEVICE).float()[None,None]for s in (u,h))

@torch.no_grad()
def one(m,db,cd,name,split,row):
    assert DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled()
    path=target(split);path.mkdir(exist_ok=True)
    src=original(split)
    stem=name[:-4];note=path/(stem+'.json')
    if note.exists():
        old=json.loads(note.read_text())
        assert old['name']==name and old['split']==split and old['added']==row['extra']
        return
    prior=json.loads((src/(stem+'_z+0.json')).read_text())
    assert prior['name']==name and prior['config']['split']==split and prior['config']['method']=='Pair32'
    x,c,b=db.read([name])
    core,box=component(row,c,b)
    if split=='test':assert row['components']>0
    old=prior['trial'][0]
    registered=(src/old['stream']).read_bytes()
    y,z=m.enc(x,b)
    before,base_img=cd.checked(y.round(),z.round())
    assert sha(before)==prior['base']['sha'] and before==(src/(stem+'_base.bin')).read_bytes()
    base=score_prediction(x,core,box,base_img)
    assert len(registered)<=len(before) and sha(registered)==old['sha']
    _,r,im,dy,idx=cd.decode(registered)
    assert dy==1 and idx==0 and r.equal(z.round())
    pred=score_prediction(x,core,box,im)
    assert pred['all_sse']==old['all_sse']
    begin=now()
    # The original analysis transform sees b. Only the search uses core and box.
    engine=Joint(m.net,x,b,core.bool(),cd.tmp)
    engine.weights=(.8*core+.18*F.max_pool2d(core,3,1,1)+.02*box)[:,0]
    engine.adjacent=F.max_pool2d(F.max_pool2d(box,16),3,stride=1,padding=1).bool()
    proposal,q,trace=engine.solve(32,12,6,6)
    elapsed=now()-begin
    assert trace['tries']<=12 and trace['measured']==1+25*len(trace['trajectory'])
    assert engine.frame==before and len(proposal)<=len(before)
    encoded,recon=cd.checked(q,r)
    assert encoded==proposal
    score=score_prediction(x,core,box,recon)
    assert score['all_sse']<=base['all_sse']*1.01 and pred['all_sse']<=base['all_sse']*1.01
    if score['score']>base['score']:
        trace['post_decode_fallback']=True
        encoded=before;score=base;q=y.round()
    if not row['components']:
        assert torch.equal(c,core) and torch.equal(b,box)
        assert encoded==registered and pred==score
    def info(blob,sc):return dict(size=len(blob),sha=sha(blob),**sc)
    preferred='direct'if (score['score'],len(encoded))<(pred['score'],len(registered))else 'primary'
    path_bytes=path/(stem+'.bin')
    if path_bytes.exists():assert path_bytes.read_bytes()==encoded
    else:path_bytes.write_bytes(encoded)
    array=path/(stem+'.npz')
    assert q.abs().max()<32767 and r.abs().max()<32767
    store_numpy(array,q=q[0].short().cpu().numpy(),r=r[0].short().cpu().numpy(),dy=np.float32(1.),idx=np.int8(0))
    report=dict(name=name,split=split,added=row['extra'],components=row['components'],
        dna=row['sha'],sha_npz=sha(array.read_bytes()),duration=elapsed,
        base=info(before,base),primary=info(registered,pred),direct=info(encoded,score),preferred=preferred,trace=trace)
    save_text(note,report)
    print('rescue',name,'additional',len(row['extra']),'bytes',list(map(len,[before,registered,encoded])),
          'second path',preferred,'elapsed',round(elapsed,2),flush=True)

def selected(split):
    rows=hints(split)
    population=[n for n,r in rows.items()if r['components']]
    if split=='train':population=[next(n for n,r in rows.items()if not r['components'])]+population
    return rows,population

def run(split):
    rows,population=selected(split)
    db=Images();m=Model('L');cd=Coder(m)
    for i,name in enumerate(population):
        one(m,db,cd,name,split,rows[name])
        print('pair complete',i+1,'/',len(population),name,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--split',choices=['train','test'],required=True)
    run(**vars(parser.parse_args()))
