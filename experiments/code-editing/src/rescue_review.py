"""After freezing all choices, independently decode new files and score the original groups."""
from rescue import *
from score import Labels,metrics
@torch.no_grad()
def evaluate():
    rows,names=selected('test')
    src=target('test');old=original('test');dest=HERE/'tables/rescue'
    dest.mkdir(exist_ok=True)
    assert {f.stem+'.png'for f in src.glob('*.json')}==set(names)
    db=Images();model=Model('L');cd=Coder(model);labels=Labels()
    records=[]
    for i,name in enumerate(names):
        stem=name[:-4];record=json.loads((src/(stem+'.json')).read_text())
        x,c,b=db.read([name])
        h,box=component(rows[name],c,b)
        before=(old/(stem+'_base.bin')).read_bytes()
        orig=json.loads((old/(stem+'_z+0.json')).read_text())['trial'][0]
        previous=(old/orig['stream']).read_bytes()
        new=(src/(stem+'.bin')).read_bytes()
        packet=src/(stem+'.npz')
        assert sha(packet.read_bytes())==record['sha_npz']
        gt=labels.get(name)
        decoded={}
        for tag,blob in [('base',before),('primary',previous),('direct',new)]:
            info=record[tag]
            assert info['sha']==sha(blob)and info['size']==len(blob)<=len(before)
            q,r,im,dy,idx=cd.decode(blob)
            assert dy==1 and idx==0 and cd.encode(q,r)==blob
            if tag=='base':hyper=r
            assert r.equal(hyper)
            if tag=='direct':
                q0,r0,_,_=read_npz(packet)
                assert q.equal(q0)and r.equal(r0)
            assert all(v==info[k]for k,v in score_prediction(x,h,box,im).items())
            total,objects=metrics(x,c,im,gt)
            decoded[tag]=dict(sha=info['sha'],size=len(blob),metrics=total,objects=objects)
        records.append(dict(name=name,preferred=record['preferred'],outputs=decoded))
        if (i+1)%10==0 or i+1==len(names):print('reviewed',i+1,len(names),name,flush=True)
    save_text(dest/'decoded.json',records)
if __name__=='__main__':evaluate()
