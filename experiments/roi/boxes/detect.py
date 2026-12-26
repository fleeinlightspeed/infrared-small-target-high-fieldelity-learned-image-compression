"""Inference inputs contain paths to original images only. No labels are loaded."""
from pathlib import Path
import numpy as np,torch,json,hashlib
from PIL import Image
from scipy.ndimage import label,find_objects
from MSHNet.model.MSHNet import MSHNet

def load(which):
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32'))]):
        a=torch.load(which+'.pt',weights_only=True,map_location='cpu')
    net=MSHNet(3)
    net.load_state_dict({k.removeprefix('module.'):v for k,v in a.get('state_dict',a).items()},strict=True)
    return net.eval()

@torch.no_grad()
def predict(net,img):
    x=np.asarray(img.convert('RGB').resize((256,256),Image.Resampling.BILINEAR))
    t=torch.tensor(x).permute(2,0,1).float()/255
    t=(t-t.new_tensor([.485,.456,.406])[:,None,None])/t.new_tensor([.229,.224,.225])[:,None,None]
    logits=net(t[None],True)[1]
    prob=torch.nn.functional.interpolate(logits,size=img.size[::-1],mode='bilinear',align_corners=False).sigmoid()
    return prob[0,0].numpy()

def rectangles(mask):
    # Pixel cells use half-open coordinates, e.g. a 1-pixel wide object has width 1.
    ids,n=label(mask,np.ones((3,3)))
    out=np.zeros_like(mask,dtype=bool)
    rects=[]
    for ys,xs in find_objects(ids):
        x,y,X,Y=xs.start,ys.start,xs.stop,ys.stop
        u,v=(X-x+3)//4,(Y-y+3)//4
        x1,y1=max(0,x-u),max(0,y-v)
        x2,y2=min(mask.shape[1],X+u),min(mask.shape[0],Y+v)
        out[y1:y2,x1:x2]=True
        rects.append(dict(original=[x,y,X,Y],expanded=[x1,y1,x2,y2]))
    assert not (mask&~out).any()
    return out,rects
def save(p,im):
    p.parent.mkdir(exist_ok=True,parents=True)
    Image.fromarray(im).save(p)
def main():
    torch.set_num_threads(4)
    prev=None
    for row in json.load(open('inputs.json')):
        ds,i,source=row['set'],row['i'],row['path']
        weight='NUDT' if ds=='NUDT' else 'IR'
        if prev!=weight:net=load(weight);prev=weight
        with Image.open(Path('../server96')/source) as img:prob=predict(net,img)
        mask=prob>.5
        roi,rect=rectangles(mask)
        p=Path('maps')/ds/str(i)
        save(p/'prediction.png',mask.astype('uint8')*255)
        save(p/'region.png',roi.astype('uint8')*255)
        save(p/'quality.png',(45+50*roi).astype('uint8'))
        save(p/'probability.png',np.rint(prob*65535).astype('uint16'))
        (p/'boxes.json').write_text(json.dumps(rect))
        print(ds,i,len(rect),int(mask.sum()),int(roi.sum()))
if __name__=='__main__':main()
