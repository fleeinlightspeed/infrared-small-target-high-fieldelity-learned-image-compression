"""Recheck each target crop and sparse point against the original dataset when present."""
from residual_stats import *
from scipy.ndimage import find_objects
from contextlib import ExitStack
import zipfile,io
def get_pixels(stream,name,mode):
    from PIL import Image
    with Image.open(io.BytesIO(stream.read(name)))as im:return np.asarray(im.convert(mode))
def choose_set():
    return next((r for r in [root/'inputs',root.parent.parent/'inputs'] if (r/'raw.zip').exists() and (r/'gt.zip').exists()),None)
def verify(n,matched,require_source=False):
    source=choose_set()
    if require_source and source is None:raise FileNotFoundError('inputs/{gt,raw}.zip required')
    det=0;depth=0;num=0
    names=(root/'inputs/test.txt').read_text().splitlines()[:n]
    baseline=read(run/'originalA/objects.csv')
    targets={(j['name'],int(j['obj'])):j for j in baseline if j['kind']=='base'}
    cues=json.loads(zlib.decompress(raw(root/'inputs/prediction.z')))
    with ExitStack()as stack:
        if source:
            raw_images,annotations=(stack.enter_context(zipfile.ZipFile(source/p))for p in ['raw.zip','gt.zip'])
        for name in names:
            file=name[:-4]+'.json'
            core=bitmap(sorted(cues[name]))
            for phase in ['ordinary','matched']if matched else ['ordinary']:
                d=loadj(root/'tables/residual664'/phase/file)
                gt=bitmap(d['gt']);lab,area,center=groups(gt)
                ref=f32(d['ref'])
                pts=bitmap(d['points'])
                if source:
                    assert np.array_equal(gt,get_pixels(annotations,name,'L')>0)
                    rgb=get_pixels(raw_images,name,'RGB').astype('f')/np.float32(255)
                    gray=((rgb[:,:,0]*.299+rgb[:,:,1]*.587)+rgb[:,:,2]*.114)*255.
                    np.testing.assert_allclose(ref,gray[gt],rtol=0.,atol=.00007)
                    if len(d['points']):np.testing.assert_allclose(f32(d['original']),gray[pts],rtol=0.,atol=.00007)
                assert (pts<=core).all()
                if phase=='ordinary':
                    a=d['outputs']['A']
                    for folder,tag in [('detections','msh'),('dna_detections','dna')]:
                        p=run/folder/file
                        if p.is_file():
                            ex=loadj(p)
                            if 'A' in ex['outcomes']:
                                assert ex['outcomes']['A']['prediction']==a['pred'][tag]
                                det+=1
                    err=(ref.astype(float)-f32(a['target']).astype(float))**2
                    for j,b in enumerate(area,1):
                        truth=targets[name,j]
                        assert int(truth['area'])==b and int(truth['hit'])==np.any(core[lab==j])
                        assert math.isclose(float(truth['mse']),err[lab[gt]==j].mean(),abs_tol=1.e-10)
                        num+=1
                assert len(d['tiles'])==len(area)
                values=np.zeros(gt.shape,np.float32)
                for tag,data in d['outputs'].items():
                    values[gt]=f32(data['target'])
                    assert len(data['cuts'])==len(area)
                    for j,((v,u),tile,buf)in enumerate(zip(find_objects(lab),d['tiles'],data['cuts']),1):
                        y,x=[min(max((a.start+a.stop)//2-16,0),224)for a in (v,u)]
                        assert tile==dict(top=y,left=x,id=j)
                        patch=f32(buf).reshape(32,32)
                        s=np.s_[y:y+32,x:x+32]
                        assert np.array_equal(patch[gt[s]],values[s][gt[s]])
                        depth+=1
    print('checked crops',depth,'original objects',num,'independent A predictions',det,'public source available',bool(source))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=664)
    p.add_argument('--matched',action='store_true');p.add_argument('--require-source',action='store_true')
    verify(**vars(p.parse_args()))
