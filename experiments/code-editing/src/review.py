"""Offline validation of selected packets on a shared, pre-ordered image set.
The saved numeric patches are decoded luma, not enhanced or resynthesized figures.
"""
from score import *
from perception import network
import base64
def gather(tag):
    packs=HERE/'runs'/tag/'packets'
    groups={}
    for path in sorted(packs.glob('*_z*.json')):
        info=json.loads(path.read_text())
        cfg=info['config']
        assert cfg['tag']==tag and cfg['split']=='test'
        groups.setdefault(info['name'],[]).append((path,info))
    return {n:g for n,g in groups.items() if len(g)==len(g[0][1]['config'].get('grid','0').split(','))}
def as_b64(a,dtype):
    return base64.b64encode(a.astype(dtype).tobytes()).decode()
def bounds(mask,side=32):
    objs,count=label(mask,np.ones((3,3)))
    result=[]
    for i,(r,c) in enumerate(find_objects(objs),1):
        mid_r,mid_c=(r.stop+r.start)//2,(c.start+c.stop)//2
        y,x=[min(max(k-side//2,0),256-side) for k in (mid_r,mid_c)]
        result.append((slice(y,y+side),slice(x,x+side),i))
    return result
def select_all(tags,limit):
    grps={tag:gather(tag)for tag in tags}
    common=set.intersection(*(set(x) for x in grps.values()))
    names=[n for n in (HERE/'inputs/test.txt').read_text().splitlines() if n in common]
    if limit:
        assert len(names)>=limit
        names=names[:limit]
    assert names
    arch=grps[tags[0]][names[0]][0][1]['config']['arch']
    assert all(rec['config']['arch']==arch for g in grps.values()for n in names for _,rec in g[n])
    selections={tag:{n:select(grps[tag][n])for n in names}for tag in tags}
    assert all(len({d[n]['base']['sha'] for d in selections.values()})==1 for n in names)
    # Preserve a larger, already verified run when reviewing a smaller matched subset.
    for tag in tags:
        filename=HERE/'runs'/tag/'chosen.json'
        prev=json.loads(filename.read_text()) if filename.exists() else {}
        for k in set(prev)&set(names):
            assert {i:x['sha']for i,x in prev[k].items()}=={i:x['sha']for i,x in selections[tag][k].items()}
        if not set(names)<set(prev):save_text(filename,selections[tag])
    return selections,grps,names,arch
@torch.no_grad()
def review(dest,tags,limit,trace_n):
    selections,grps,names,arch=select_all(tags,limit)
    path=HERE/'tables'/dest;path.mkdir(parents=True,exist_ok=True)
    m=Model(arch);cd=Coder(m);d=network()
    labels=Labels();data=Images()
    bodies={tag:([],[],[]) for tag in tags};trace=[];patches={}
    for ind,n in enumerate(names):
        x,c,b=data.read([n])
        mask=labels.get(n);regions=bounds(mask);box=b[0,0].cpu().numpy();core=c[0,0].cpu().numpy()
        cache={};viz={}
        img=luma(x)[0,0].cpu().numpy()
        cuts=[dict(left=xx.start,top=yy.start,id=i,ref=as_b64(np.rint(img[yy,xx]),'u1'),
                mask=as_b64(mask[yy,xx],'u1'),pred=as_b64(core[yy,xx],'u1'),
                box=as_b64(box[yy,xx],'u1')) for yy,xx,i in regions]
        for tag in tags:
            folder=HERE/'runs'/tag
            base=selections[tag][n]['base']
            basic,objs,percept=bodies[tag]
            variants=list(selections[tag][n].items())
            if ind<trace_n:
                variants+=[('trace',r) for _,meta in grps[tag][n] for r in meta['trial']]
            for kind,r in variants:
                payload=(folder/'packets'/r['stream']).read_bytes()
                h=sha(payload)
                assert h==r['sha'] and len(payload)==r['size']
                if h not in cache:
                    q,z,im,dy,i=cd.decode(payload)
                    assert float(np.float32(r['dy']))==dy and r['zidx']==i
                    assert abs(score_prediction(x,c,b,im)['score']-r['score'])<.05
                    if kind!='base' and '_s' in r['stream']:
                        q0,z0,d0,i0=read_npz(folder/(Path(r['stream']).stem+'.npz'))
                        assert q.equal(q0) and z.equal(z0) and i0==i and dy==d0
                    row,objects=metrics(x,c,im,mask)
                    dists=float(d(x,im))
                    assert math.isfinite(dists)
                    intensity=luma(im)[0,0].cpu().numpy()
                    cache[h]=row,objects,dists,[as_b64(intensity[y1,x1],'<f4')for y1,x1,_ in regions]
                row,objects,dists,pix=cache[h]
                value=dict(tag=tag,arch=arch,name=n,kind=kind,step=r['step'],bytes=len(payload),dy=r['dy'],dz=r['dz'],seconds=r['time'],delta_bytes=len(payload)-base['size'],baseline=int(h==base['sha']),sha=h,**row)
                if kind=='trace':
                    trace.append(dict(**value,dists=dists,pred_ratio=r['score']/base['score'],full_ratio=r['all_sse']/base['all_sse'],objective=r['objective']))
                    continue
                basic.append(value)
                percept.append(dict(name=n,kind=kind,sha=h,dists=dists))
                objs.extend(dict(tag=tag,name=n,kind=kind,**ob)for ob in objects)
                label1=arch if kind=='base' else tag+'_'+kind
                if tag=='Zlocal' and kind=='cap':continue
                viz[label1]=dict(sha=h,step=r['step'],packet=len(payload),target=10*math.log10(65025*int(mask.sum())/row['target_sse']),pixel=pix)
        patches[n]=dict(cuts=cuts,options=viz)
        print('reviewed',ind+1,len(names),n,len(cache),'unique frames',flush=True)
    for tag in tags:
        folder=HERE/'runs'/tag
        snapshot=path/'evaluated'/tag;snapshot.mkdir(parents=True,exist_ok=True)
        save_text(snapshot/'chosen.json',selections[tag])
        live=json.loads((folder/'chosen.json').read_text())
        for fname,seq in zip(('results','objects','dists'),bodies[tag]):
            rows_csv(snapshot/(fname+'.csv'),seq)
            if set(names)==set(live):rows_csv(folder/(fname+'.csv'),seq)
    if trace:rows_csv(path/'trajectory.csv',trace)
    save_text(path/'patches.json',patches)
    print('done',dest,len(patches),len(trace))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('jobs',nargs='+')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--trace',type=int,default=0)
    a=p.parse_args();review(a.dest,a.jobs,a.limit,a.trace)
