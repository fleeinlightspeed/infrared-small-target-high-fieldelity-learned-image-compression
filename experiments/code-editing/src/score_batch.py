"""Decode selected complete files only after writing the global allocation."""
from review import *
@torch.no_grad()
def evaluate(table):
    path=HERE/'tables'/table
    state=json.loads((path/'allocations.json').read_text())
    m=Model(state['arch']);cd=Coder(m);d=network()
    labels=Labels();data=Images();report=[];obj=[]
    for j,base in enumerate(state['decisions']['base']):
        n=base['name'];x,c,b=data.read([n]);gt=labels.get(n);cache=set()
        for which,records in state['decisions'].items():
            r=records[j]
            assert r['name']==n
            stream=(HERE/'runs'/r['tag']/'packets'/r['stream']).read_bytes()
            h=sha(stream)
            assert h==r['sha'] and len(stream)==r['size']
            if h in cache:continue
            q,z,im,dy,i=cd.decode(stream)
            assert float(np.float32(r['dy']))==dy and r['zidx']==i
            score=score_prediction(x,c,b,im)
            assert abs(score['score']-r['score'])<.05 and abs(score['all_sse']-r['all_sse'])<.5
            info,objects=metrics(x,c,im,gt)
            report.append(dict(name=n,sha=h,bytes=len(stream),dists=float(d(x,im)),**info))
            obj.extend(dict(name=n,sha=h,**o) for o in objects)
            cache.add(h)
        if j%16==0:print('decoded',j+1,n,len(cache),flush=True)
    rows_csv(path/'decoded.csv',report)
    rows_csv(path/'object_scores.csv',obj)
    print('finished',table,len(report),'independently decoded outputs',len(obj),'objects')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('table')
    evaluate(**vars(p.parse_args()))
