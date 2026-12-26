from train import get_image, images, torch, hashlib
from regions import read,Regions
torch.set_num_threads(2)
h=hashlib.sha256()
for p in sorted(images('train')+images('test'),key=lambda p:p.name):
    h.update(get_image(p).permute(1,2,0).contiguous().numpy().tobytes())
assert h.hexdigest()==read('cores.z')[0]
print('RGB hashes verified',h.hexdigest())
for split in ['train','test']:
    paths=images(split)
    a=Regions(paths,split,'I').get(device='cpu')
    b=Regions(paths,split,'J').get(device='cpu')
    k=Regions(paths,split,'K')
    assert torch.equal(a>0,b>0) and torch.equal(b,k.get(device='cpu'))
    print(split,len(paths),'boxes',sum(map(len,k.parts)),'core',int((b==1).sum()),'ring',int((b==.6).sum()),'outer',int((b==.3).sum()))
    for g in 'LM':
        model_maps=Regions(paths,split,g)
        assert torch.equal(model_maps.get(device='cpu'),a)
        if split=='train':
            for e in [1,2,50,100]:
                dropped=model_maps.get(e,'cpu')
                assert torch.equal(dropped,k.get(e,'cpu')>0)
                assert model_maps.dropped==k.dropped
    print('L/M binary inputs and dropout schedules verified',split)
    if split=='train':
        d=k.get(1,'cpu')
        assert torch.equal(d,k.get(1,'cpu')) and torch.all(d<=b) and (d<b).any()
        print('epoch 1 dropped',k.dropped)
        assert not torch.equal(d,k.get(2,'cpu'))
from train import get_gt,HERE
from scipy.ndimage import label
import numpy as np,json
miss=[]
miss_objects=[]
for p,roi in zip(paths,a):
    ids,n=label(get_gt(p)[0].numpy(),np.ones((3,3)))
    hits=set(np.unique(ids[roi[0].numpy()>0]))
    if len(hits-{0})<n: miss.append(p.name)
    miss_objects.extend([[p.name,j] for j in range(1,n+1) if j not in hits])
print('D mask misses',len(miss),'images',len(miss_objects),'objects')
(HERE/'misses.json').write_text(json.dumps(dict(images=miss,objects=miss_objects)))
