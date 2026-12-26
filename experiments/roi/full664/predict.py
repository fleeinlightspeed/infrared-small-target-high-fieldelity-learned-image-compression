from pathlib import Path
import sys,json,time,hashlib
sys.path.insert(0,str(Path('boxes').resolve()))
from detect import load,predict,rectangles,save
from geometry import rotated
import numpy as np,torch
from PIL import Image
D=Path('full664')
torch.set_num_threads(4)
start=time.time()
net=load('boxes/NUDT')
with torch.no_grad():
    for i,r in enumerate(json.load(open(D/'manifest.json'))):
        img=Image.open(D/'image'/r['name'])
        prob=predict(net,img)
        mask=prob>.5
        region,coords=rectangles(mask)
        rot,rcoords=rotated(mask)
        f=D/'maps'/Path(r['name']).stem
        for name,arr in [('pred',mask),('box',region),('rot',rot)]:
            save(f/(name+'.png'),arr.astype('uint8')*255)
        (f/'boxes.json').write_text(json.dumps(dict(axis=coords,rot=rcoords)))
        if i%50==0: print(i,round(time.time()-start,1))
print('finished',i+1,time.time()-start)
