"""Decode previously selected native IRSTD-1K files and only then evaluate annotations."""
from native import *
from native_hints import ROOT
from check_prediction import read_net
from score import metrics

class Detector:
    def __init__(self):
        self.net=read_net().to(DEVICE)
        self.mu=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
        self.sd=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]
    def detect(self,x):
        z=self.net((x-self.mu)/self.sd,True)[1]
        pred=F.interpolate(z,DIMS,mode='bilinear',align_corners=False).sigmoid()>.5
        return pred[0,0].cpu().numpy()

def assess(gt,mask):
    components,n=label(gt,np.ones((3,3)))
    hit=int((np.bincount(components[mask],minlength=n+1)[1:]>0).sum())
    return dict(indices=np.flatnonzero(mask).tolist(),hit=hit,tp=int((gt&mask).sum()),
                fp=int((~gt&mask).sum()),fn=int((gt&~mask).sum()))

@torch.no_grad()
def run(table,start,n,paper_count):
    d=HERE/'tables'/table/'metrics'
    d.mkdir(parents=True,exist_ok=True)
    db=NativeData();a=read_a();m=Model('L');cd=NativeCoder(m)
    detector=Detector()
    src=folder('test','search')
    seq=names('test')[start:start+n]
    assert len(seq)==n and start+n<=201
    gt_zip=zipfile.ZipFile(ROOT/'gt.zip')
    for j,name in enumerate(seq):
        key=name[:-4]
        include_paper=(j+start)<paper_count
        out=d/(key+'.json')
        if out.exists():
            assert json.loads(out.read_text())['paper']==include_paper
            continue
        meta=json.loads((src/(key+'.json')).read_text())
        assert meta['split']=='test' and meta['name']==name
        selections={k:(src,val) for k,val in meta['choices'].items()}
        assert list(selections)==['A','L','Z16','Z32','Pair16','Pair32']
        if include_paper:
            for kind in ('gao','li02'):
                f=folder('test',kind)
                refs=json.loads((f/(key+'_selection.json')).read_text())
                assert refs['base']['sha']==selections['L'][1]['sha']
                for rule in ('raw','cap'):
                    selections[kind+'_'+rule]=(f/'packets',refs[rule])
        # No choice can change after this point.
        content=gt_zip.read(name)
        assert sha(content)==db.raw[name]['gt']
        with Image.open(io.BytesIO(content))as img:
            gt=np.asarray(img.convert('L'))>0
        x,c,b=db.read([name])
        original=detector.detect(x)
        rec=dict(name=name,paper=include_paper,original=assess(gt,original),
                 core_diff=int(np.count_nonzero(original!=c[0,0].cpu().numpy().astype(bool))),
                 hint=assess(gt,c[0,0].cpu().numpy().astype(bool)),outputs={})
        cache={}
        with np.load(src/(key+'.npz'),allow_pickle=False)as arr:
            assert sha((src/(key+'.npz')).read_bytes())==meta['file_sha']
            for tag,(location,v)in selections.items():
                frame=(location/v['stream']).read_bytes()
                assert len(frame)==v['size'] and sha(frame)==v['sha']
                h=v['sha']
                if h not in cache:
                    if tag=='A':q,im,_=wire.decode(a,frame,MODE,cd.tmp)
                    else:
                        q,r,im,dy,idx=cd.decode(frame)
                        if tag in arr.files:
                            assert dy==1. and idx==0
                            assert np.array_equal(q[0].cpu().numpy(),arr[tag])
                            assert np.array_equal(r[0].cpu().numpy(),arr['hyper'])
                        elif tag.startswith(('gao','li02')):
                            q0,r0,dy0,j0=read_npz(location.parent/(Path(v['stream']).stem+'.npz'))
                            assert q0.equal(q) and r0.equal(r) and dy0==dy and j0==idx
                    err=score_prediction(x,c,b,im)
                    assert abs(err['score']-v['score'])<.03
                    totals,items=metrics(x,c,im,gt)
                    y=luma(im).round().clamp(0,255)/255.
                    detection=assess(gt,detector.detect(y.expand(-1,3,-1,-1)))
                    cache[h]=dict(sha=h,bytes=len(frame),metrics=totals,objects=items,detection=detection)
                rec['outputs'][tag]=cache[h]
        save_text(out,rec)
        if j%5==0 or j+1==n:print('reviewed',j+1,n,name,len(cache),'distinct files',flush=True)
    gt_zip.close()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--table',default='external')
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--paper-count',type=int,default=32)
    run(**vars(p.parse_args()))
