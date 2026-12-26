"""Verify cached detection instructions independently from public MSHNet weights. No labels."""
from base import *
from scipy.ndimage import label, find_objects
import csv,importlib.util
def read_net():
    d=HERE/'cache'
    if not (d/'NUDT.pt').is_file():
        d=HERE.parent/'roi3'/'boxes'
    p=d/'MSHNet.py'
    if not p.exists():p=d/'MSHNet/model/MSHNet.py'
    assert sha(p.read_bytes())=='2cb87bbc2c8cd6d7053df9ffb4c0ea7f01acf65c4d1750dd93ac639a94e44c0e'
    definition=importlib.util.spec_from_file_location('mshnet_check',p)
    module=importlib.util.module_from_spec(definition)
    definition.loader.exec_module(module)
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32'))]):
        ck=torch_data(d/'NUDT.pt','16df487cba46577d8ace25e6a114e9310e86040ee79337a03fafeb83ccf6a0fa')
    net=module.MSHNet(3)
    net.load_state_dict({k.removeprefix('module.'):v for k,v in ck.get('state_dict',ck).items()},strict=True)
    return net.eval().requires_grad_(False)
@torch.no_grad()
def check():
    data=Images();net=read_net()
    mean=torch.tensor([.485,.456,.406])[None,:,None,None]
    std=torch.tensor([.229,.224,.225])[None,:,None,None]
    seq=(HERE/'inputs/test.txt').read_text().splitlines()
    result=[]
    for i,name in enumerate(seq):
        x,c,box=[a.cpu() for a in data.read([name])]
        logits=net((x-mean)/std,True)[1]
        pred=F.interpolate(logits,(256,256),mode='bilinear',align_corners=False).sigmoid()
        core=pred>.5;roi=torch.zeros_like(c)
        for y,xs in find_objects(label(core[0,0].numpy(),np.ones((3,3)))[0]):
            roi[:,:,span(y),span(xs)]=1
        result.append(dict(name=name,predicted_pixels=int(core.sum()),cached_pixels=int(c.sum()),different_pixels=int((core!=c.bool()).sum()),
                           box_pixels=int(roi.sum()),different_box_pixels=int((box!=roi).sum()),threshold_margin=float((pred-.5).abs().min())))
        if i%50==0:print(i+1,name,'mismatched images',sum(r['different_pixels']>0 for r in result),flush=True)
    dest=HERE/'checks'
    dest.mkdir(exist_ok=True)
    with (dest/'masks.csv').open('w',newline='',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
    print(len(result),'checked',sum(r['different_pixels']for r in result),'core pixels differ',sum(r['different_box_pixels'] for r in result),'box pixels differ')
if __name__=='__main__':check()
