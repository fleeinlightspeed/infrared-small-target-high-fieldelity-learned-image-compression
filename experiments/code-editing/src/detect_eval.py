"""Secondary evaluation on *frozen* packet choices. Never used by the encoders."""
from score import *
from anchor_a import SOURCE,INFERENCE,MODEL,id_of
from check_prediction import read_net

def original_net():
    if os.environ.get('CE_A_CKPT'):
        ck=torch_data(Path(os.environ['CE_A_CKPT']),SOURCE)
    else:
        p=HERE/'cache/A.pt'
        if not p.exists():p=HERE.parent/'night-study/weights/A.pt'
        ck=torch_data(p,INFERENCE)
    assert ck['epoch']==100 and id_of(ck['model'])==MODEL
    net=FrequencyAwareTransFormer()
    net.load_state_dict(ck['model'],strict=True);del ck
    net.eval().requires_grad_(False).to(DEVICE)
    net.entropy_bottleneck.update(force=True)
    return net

class Secondary:
    def __init__(self):
        self.det=read_net().to(DEVICE)
        self.mu=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
        self.sigma=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]
    def predicted(self,gray):
        x=(gray.round().clamp(0,255)/255.).repeat(1,3,1,1)
        return self.input(x)
    def input(self,x):
        logits=self.det((x-self.mu)/self.sigma,True)[1]
        mask=F.interpolate(logits,(256,256),mode='bilinear',align_corners=False).sigmoid()>.5
        return mask[0,0].cpu().numpy()

class Reference:
    def __init__(self,x,c,gt):
        self.gray=luma(x)[0,0].cpu().numpy().astype(float)
        self.cache=c[0,0].cpu().numpy().astype(bool)
        self.gt=gt
        self.objects=[]
        lab,num=label(gt,np.ones((3,3)))
        for ind in range(1,num+1):
            part=lab==ind
            ring=maximum_filter(part,size=7,mode='constant',cval=False)&~gt
            self.objects.append((part,ring,bool(self.cache[part].any())))
    def metrics(self,gray,mask):
        y=gray[0,0].cpu().numpy().astype(float)
        delta=y-self.gray
        sse=delta**2
        inside=mask & self.gt
        hit=saved=prior=small=small_hit=usable=0
        contrast=0.
        for target,surround,previous in self.objects:
            good=int(mask[target].any())
            prior+=int(previous);hit+=good;saved+=good*int(previous)
            if target.sum()<=16:small+=1;small_hit+=good
            if surround.any():
                contrast+=abs(delta[target].mean()-delta[surround].mean());usable+=1
        return dict(tp=int(inside.sum()),fp=int((mask&~self.gt).sum()),fn=int((self.gt&~mask).sum()),
               hit=hit,saved=saved,prior=prior,recovered=hit-saved,count=len(self.objects),
               small=small,small_hit=small_hit,contrast=float(contrast),rings=usable,
               target_sse=float(sse[self.gt].sum()),bg_sse=float(sse[~self.gt].sum()),
               cache_diff=int((mask!=self.cache).sum()),prediction=np.flatnonzero(mask).tolist())

@torch.no_grad()
def study(table,start,n,job):
    assert torch.are_deterministic_algorithms_enabled() and DEVICE=='cuda'
    source=HERE/'tables'/table
    info=json.loads((source/'stats.json').read_text())
    assert info['rows'][0]['label']=='L'
    names=info['names'][start:start+n]
    assert len(names)==n and names==(HERE/'inputs/test.txt').read_text().splitlines()[start:start+n]
    folder=HERE/'runs'/job;folder.mkdir(parents=True,exist_ok=True)
    A=HERE/'runs/originalA'
    reference={v['name']:v for v in json.loads((A/'manifest.json').read_text())['images']}
    choices={};records={}
    for i,r in enumerate(info['rows']):
        key=r['label']
        if i==0:t=info['rows'][1]['label'].rsplit('_',1)[0];kind='base'
        else:t,kind=key.rsplit('_',1)
        if t not in choices:
            choices[t]=json.loads((source/'evaluated'/t/'chosen.json').read_text())
        records[key]=(t,kind)
    labels=Labels();db=Images();d=Secondary();a=original_net();cd=Coder(Model('L'))
    for i,name in enumerate(names):
        dst=folder/(name[:-4]+'.json')
        streams={'A':(A/'packets',reference[name])}
        for key,(t,kind) in records.items():
            streams[key]=HERE/'runs'/t/'packets',choices[t][name][kind]
        if dst.exists():
            old=json.loads(dst.read_text())
            assert old['name']==name and list(old['outcomes'])==['input','input_gray',*streams.keys()]
            assert all(old['outcomes'][k]['sha']==m['sha']for k,(_,m)in streams.items())
            continue
        x,c,_=db.read([name])
        ref=Reference(x,c,labels.get(name))
        original=luma(x)
        orig_mask=d.input(x)
        gray_mask=orig_mask if torch.equal(original.round().repeat(1,3,1,1),(x*255.).round()) else d.predicted(original)
        outcomes=dict(input=dict(sha='input',**ref.metrics(original,orig_mask)),
                      input_gray=dict(sha='input_gray',**ref.metrics(original,gray_mask)))
        cache={}
        for key,(path,meta) in streams.items():
            data=(path/meta['stream']).read_bytes()
            h=sha(data)
            assert h==meta['sha'] and len(data)==meta['size']
            cachekey=('A' if key=='A' else 'L',h)
            if cachekey not in cache:
                if key=='A':
                    q,im,_=wire.decode(a,data,'skip_local',cd.tmp)
                    assert sha(q.int().cpu().numpy().tobytes())==meta['integer_sha']
                else:_,_,im,_,_=cd.decode(data)
                yy=luma(im)
                cache[cachekey]=dict(sha=h,**ref.metrics(yy,d.predicted(yy)))
            outcomes[key]=cache[cachekey]
        save_text(dst,dict(name=name,table=table,outcomes=outcomes))
        if (i+1)%8==0 or i+1==n:print('secondary',i+1,n,name,len(cache),'decodes',flush=True)
    print('finished',n,'images',table,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('table');p.add_argument('--start',type=int,default=0)
    p.add_argument('--n',type=int,required=True);p.add_argument('--job',default='detections')
    study(**vars(p.parse_args()))
