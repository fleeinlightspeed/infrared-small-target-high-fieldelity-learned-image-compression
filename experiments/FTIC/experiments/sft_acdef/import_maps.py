from train import HERE, images, get_image, save
import hashlib,json,zlib,math,torch,sys

torch.set_num_threads(2)
changed='--p04' in sys.argv
expected,rows=json.loads(zlib.decompress((HERE/('pred04.z' if changed else 'pred.z')).read_bytes()))
splits={s:images(s) for s in (('test',) if changed else ('train','test'))}
paths=sorted(splits.get('train',[])+splits['test'],key=lambda p:p.name)
assert [p.name for p in paths]==sorted(rows)
h=hashlib.sha256()
for p in paths:
    h.update(get_image(p).permute(1,2,0).contiguous().numpy().tobytes())
assert h.hexdigest()==expected
print('verified RGB images',len(paths),expected)
def span(a,b,size):
    mid=(a+b)/2
    half=max(size/2,.75*(b-a))
    return slice(max(0,math.floor(mid-half)),min(256,math.ceil(mid+half)))

for split,paths in splits.items():
    out=dict(names=[p.name for p in paths])
    for key,size in [('fixed',0),('adaptive',16)]:
        t=torch.zeros(len(paths),1,256,256,dtype=torch.bool)
        for i,p in enumerate(paths):
            for x,y,X,Y in rows[p.name]:
                t[i,0,span(y,Y,size),span(x,X,size)]=True
        print(split,key,len(t),int(t.sum()),int(t.flatten(1).any(1).sum()))
        out[key]=t
    assert (out['adaptive']>=out['fixed']).all()
    save(out,HERE/(split+('_maps_p04.pt' if changed else '_maps.pt')))
