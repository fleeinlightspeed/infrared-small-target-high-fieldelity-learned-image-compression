"""MSHNet CPU hints for IRSTD-1K at the original 512x512. No label access."""
from check_prediction import read_net
from base import *
ROOT=HERE/'inputs/native'
def names(split):
    a=(ROOT/(split+'.txt')).read_text().splitlines()
    assert split in ('train','test')and len(a)==(2 if split=='train'else 201)
    return a

def as_image(raw):
    with Image.open(io.BytesIO(raw))as im:
        assert im.size==(512,512) and im.mode=='RGB'
        return torch.from_numpy(np.array(im)).permute(2,0,1).contiguous()[None].float()/255

def expand(s):
    c=(s.start+s.stop)/2
    r=max(8,.75*(s.stop-s.start))
    return slice(max(0,math.floor(c-r)),min(512,math.ceil(c+r)))

def prompt(pixels):
    c=np.zeros((512,512),dtype=np.float32)
    c.flat[pixels]=1
    assert len(pixels)==int(c.sum())
    b=np.zeros_like(c)
    components,num=label(c.astype(bool),np.ones((3,3)))
    for rows,cols in find_objects(components):
        b[expand(rows),expand(cols)]=1
    assert np.all(b>=c)
    return torch.from_numpy(c)[None,None],torch.from_numpy(b)[None,None],num

class NativeData:
    def __init__(self):
        self.src=zipfile.ZipFile(ROOT/'raw.zip')
        self.raw=json.loads((ROOT/'integrity.json').read_text())['files']
        self.pred=json.loads((ROOT/'hints.json').read_text())
    def read(self,seq):
        name,=seq
        content=self.src.read(name)
        assert sha(content)==self.raw[name]['raw']
        x=as_image(content)
        values=self.pred[name]
        core,box,total=prompt(values['indices'])
        assert values['objects']==total and int(box.sum())==values['box']
        return tuple(t.to(DEVICE)for t in (x,core,box))

@torch.no_grad()
def run():
    detector=read_net().cpu()
    mu=torch.tensor([.485,.456,.406])[None,:,None,None]
    sig=torch.tensor([.229,.224,.225])[None,:,None,None]
    keys=names('train')+names('test')
    manifest=json.loads((ROOT/'integrity.json').read_text())['files']
    hints={}
    with zipfile.ZipFile(ROOT/'raw.zip')as z:
        for i,key in enumerate(keys):
            content=z.read(key)
            assert sha(content)==manifest[key]['raw']
            x=as_image(content)
            logits=detector((x-mu)/sig,True)[1]
            assert torch.isfinite(logits).all()
            prob=F.interpolate(logits,(512,512),mode='bilinear',align_corners=False).sigmoid()[0,0]
            pixels=np.flatnonzero((prob>.5).numpy()).tolist()
            _,b,count=prompt(pixels)
            hints[key]=dict(indices=pixels,objects=count,box=int(b.sum()))
            if i%20==0:print(i+1,key,len(pixels),count,flush=True)
    dest=ROOT/'hints.json'
    if dest.exists():assert hints==json.loads(dest.read_text())
    else:dest.write_text(json.dumps(hints,separators=(',',':')))
    print(len(hints),'hints',sum(int(v['objects']==0)for k,v in hints.items() if k in keys[2:]),'empty test prompts',sha(dest.read_bytes()))
if __name__=='__main__':run()
