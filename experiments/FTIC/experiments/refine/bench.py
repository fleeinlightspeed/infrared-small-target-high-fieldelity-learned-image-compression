"""One dedicated GPU. Times exclude detection/cache loading, report both ends."""
import torch,os,random,csv,json
import numpy as np
from search import HERE,BASE,wire,images,load_model,MODE,inputs,get_image,Search,Decoder,write_csv
from evaluate import Encoder
from balance import Balance

@torch.no_grad()
def main():
    tmp=HERE/f'bench-{os.getpid()}.bin'
    net=load_model('Q')
    paths=images('test')
    maps=inputs(paths,'test')
    ids=np.random.default_rng(42123).choice(len(paths),34,replace=False)
    rows=[]
    order=['Q','V','T','X']
    for j,i in enumerate(ids):
        p=paths[i]
        x=get_image(p)[None].float().cuda()/255.
        roi,core=[a.cuda() for a in maps[i]]
        for tag in order[j%4:]+order[:j%4]:
            start=wire.now()
            if tag=='Q':
                f,q,_=wire.encode(Encoder(net,roi),x,(256,256),MODE,tmp)
            else:
                typ=Balance if tag=='X' else Search
                task=typ(net,x,roi,core,tmp)
                f,q,_=task.run({'T':8,'V':1,'X':16}[tag],16,.30,.002,0)
            elapsed=wire.now()-start
            rec,_,_=wire.decode(Decoder(net,f),f,MODE,tmp)
            dec=wire.now()-start-elapsed
            assert torch.equal(q,rec)
            folder=BASE/'Q/eval_100' if tag=='Q' else HERE/tag
            ref=folder/(p.stem+'.flx')
            match=(ref.read_bytes()==f) if ref.is_file() else None
            if tag=='Q':assert match
            if j>=2:
                rows.append(dict(group=tag,name=p.name,enc_ms=elapsed*1e3,dec_ms=dec*1e3,bytes=len(f),sha=wire.digest(f),same=match))
        print(j+1,p.name,flush=True)
    tmp.unlink(missing_ok=True)
    write_csv(HERE/'bench.csv',rows)
    for g in order:
        t=[r['enc_ms'] for r in rows if r['group']==g]
        print(g,len(t),round(np.mean(t),1),round(np.median(t),1),flush=True)
    print('FINISHED bench')
if __name__=='__main__':main()
