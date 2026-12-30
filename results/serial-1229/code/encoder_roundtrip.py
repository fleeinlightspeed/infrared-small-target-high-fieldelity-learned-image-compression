"""One CPU wiring check of a packaged policy.

The real deployed FTIC-L is NOT available to this test. A random backbone is
paired with an identical random decoder. Only synthetic images are used.
The actual encoder/decoder and FLX1 entropy coding are exercised. CUDA graph
capture is replaced by eager CPU execution of the same padded function.
"""
import io,os,json,sys,hashlib
from pathlib import Path
from unittest.mock import patch
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
from PIL import Image
import torch
from base import FrequencyAwareTransFormer,LowerBound,Model,augment
from pack import Coder
from dynamic_cache import FrameCache
import deploy,reduced_infer,runtime,base
import dynamic_graph as graph
from dynamic_infer import read_pixels,from_mask
N=Path(__file__).resolve().parents[1]
def random_backbone(kind='L'):
    # Follow experiments/code-editing/ops/smoke_reduced_dynamic.py.
    assert kind=='L'
    torch.manual_seed(917)
    m=Model.__new__(Model)
    m.name=kind
    m.net=FrequencyAwareTransFormer()
    augment(m.net,'D')
    m.net.eval().requires_grad_(False)
    m.eb=m.net.entropy_bottleneck
    m.eb.update(force=True)
    m.med=m.eb._get_medians().unsqueeze(0)
    m.ybound=LowerBound(1./65536);m.zbound=LowerBound(1e-9);m.sbound=LowerBound(.01)
    return m
def eager(self,obs,period,offset):
    self.executions+=1
    return graph.unpack(runtime.padded(self.actor,obs,period,offset))
def pixels():
    image=np.random.default_rng(1229).integers(0,256,size=(256,256),dtype=np.uint8)
    f=io.BytesIO()
    Image.fromarray(image).save(f,format='PNG')
    mask=np.zeros_like(image);mask[108:119,104:115]=255
    return f.getvalue(),mask
@torch.no_grad()
def run(arm):
    assert __debug__ and base.DEVICE=='cpu'
    torch.set_num_threads(2)
    assert all(Path(m.__file__).resolve().parent==N/'encoder/src' for m in (deploy,reduced_infer,runtime,base))
    raw,mask=pixels()
    target=N/'encoder_wiring';target.mkdir(exist_ok=True)
    logs=[]
    with patch.object(reduced_infer,'Model',side_effect=random_backbone),patch.object(graph.GraphActor,'block',eager):
        enc=deploy.open_encoder(arm)
        assert not hasattr(enc.model.net,'g_s')
        decoder=Coder(random_backbone())
        for kind,core in [('one_blob',mask),('empty',np.zeros_like(mask))]:
            x=read_pixels(raw)
            _,box=from_mask(core)
            y,z=decoder.m.enc(x,box)
            plain=decoder.encode(y.round(),z.round())
            packets=[]
            pack_frame=FrameCache.encode
            def capture(cache,indices):
                ans=pack_frame(cache,indices)
                packets.append((ans,indices.clone()))
                return ans
            with patch.object(FrameCache,'encode',capture):
                frame,info=enc.compress(raw,core)
            assert 1<=len(packets)<=2 and packets[0][0]==plain
            assert torch.equal(packets[0][1],y.round())
            assert frame==packets[-1][0] if info['reason']=='accepted' else frame==plain
            trial_bytes=None;trial_edits=None
            if len(packets)==2:
                trial,qt=packets[1]
                trial_bytes=len(trial)
                trial_edits=int((qt-y.round()).abs().sum())
                assert 0<trial_edits<=enc.opts.steps and (qt-y.round()).abs().max()<=1
                q2,r2,x2,d2,i2=decoder.decode(trial)
                assert torch.equal(q2,qt) and torch.equal(r2,z.round()) and torch.isfinite(x2).all()
                assert decoder.encode(q2,r2,d2,i2,explicit=False)==trial
                assert (trial_bytes>len(plain))==(info['reason']=='bytes')
            assert len(frame)<=len(plain)==info['baseline_bytes']
            assert frame[:4]==b'FLX1' and info['reconstructions']==0 and not hasattr(enc.model.net,'g_s')
            q,r,rec,dy,idx=decoder.decode(frame)
            num=int((q-y.round()).abs().sum())
            assert num==info['edits'] and num<=enc.opts.steps and torch.equal(z.round(),r)
            assert torch.isfinite(rec).all()
            assert decoder.encode(q,r,dy,idx,explicit=False)==frame
            if kind=='empty':assert frame==plain and num==0
            logs.append(dict(mask=kind,trial_bytes=trial_bytes,trial_edits=trial_edits,bytes=len(frame),L_bytes=len(plain),edits=num,blocks=info['passes'],decision=info['reason'],
                      sha=hashlib.sha256(frame).hexdigest(),encoder_synthesis=0,entropy_roundtrip=True))
            print(arm,kind,info['reason'],num,len(frame),len(plain),trial_edits,trial_bytes,flush=True)
    out=dict(arm=arm,real_ftic_l=False,random_backbone_seed=917,synthetic_image_seed=1229,cuda_graph=False,
             device='cpu',torch=str(torch.__version__),records=logs)
    (target/(arm+'.json')).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1])
