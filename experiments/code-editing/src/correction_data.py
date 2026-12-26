"""Read the public training inputs and the original detector predictions. No GT."""
from base import *

class Train(Images):
    def __init__(self):
        d=HERE/'inputs/correction'
        hashes=json.loads((d/'inputs.json').read_text())
        with (d/'train.zip').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==hashes['train_inputs']
        packed=(d/'train_predictions.z').read_bytes()
        assert sha(packed)==hashes['cues']
        self.zip=zipfile.ZipFile(d/'train.zip')
        self.cores=json.loads(zlib.decompress(packed))
        train=sequence('train')
        assert train==list(self.cores)==self.zip.namelist()
        assert set(sequence('test')).isdisjoint(train)
def sequence(split):
    assert split in ('train','test')
    keys=(HERE/'inputs'/(split+'.txt')).read_text().splitlines()
    assert len(keys)==len(set(keys))==(663 if split=='train'else 664)
    return keys

@torch.no_grad()
def verify():
    import csv
    from check_prediction import read_net
    assert DEVICE=='cpu'
    data=Train();net=read_net()
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    out=[]
    for i,name in enumerate(sequence('train')):
        x,c,b=data.read([name])
        logits=net((x-mean)/std,True)[1]
        margin=F.interpolate(logits,(256,256),mode='bilinear',align_corners=False).sigmoid()-.5
        core=margin>0
        box=torch.zeros_like(c)
        for y,xs in find_objects(label(core[0,0].numpy(),np.ones((3,3)))[0]):
            box[:,:,span(y),span(xs)]=1
        out.append(dict(name=name,pred=int(core.sum()),core=int((core!=c.bool()).sum()),box=int((box!=b).sum()),margin=float(margin.abs().min())))
        if i%64==0:print('verified',i+1,'different pixels',sum(r['core']for r in out),flush=True)
    with (HERE/'checks/train_masks.csv').open('w',newline='',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print('training predictions',len(out),'core',sum(r['core']for r in out),'box',sum(r['box']for r in out))
    assert all(r['core']==r['box']==0 for r in out)
if __name__=='__main__':verify()
