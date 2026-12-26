"""One-packet FTIC-A with optional detector and luminance correction.
The decoder needs only the selected fixed decoder, a frame and the matching arithmetic stack.
"""
import os
os.environ.setdefault('CE_STRICT','1')
from pack import *
from anchor_stream import BASE,MAGS,wrap,unwrap,pack_side,dimensions
from residual_net import load_filter
from block_stream import MAGIC,block_side,separate,attach
from check_prediction import read_net
import fold_stream as fold

ALLOWED=((256,256),(512,512))
ROUTES=('A','Blind','One','Three','Guided','Slim','Aligned','AlignedNet','Sharp','Feed','Unit','Block','BudgetBlock','Fold','BudgetFold')
FOLD={'Fold','BudgetFold'}
BLOCK={'Block','BudgetBlock'}
POST={'Guided','AlignedNet','Blind'}
PREDICT=set(ROUTES)-{'A','Blind'}
ADJUST={'Slim','Aligned','AlignedNet','BudgetBlock','BudgetFold'}
EXTRA=dict(One=1,Three=3,Guided=3,Aligned=3,AlignedNet=3)
EXTRA_DIR=HERE/'runs/extraA'
def parameters():
    ref=EXTRA_DIR/'filter/model.json'
    net=EXTRA_DIR/'filter/epoch_100.pt'
    if not ref.is_file():ref=HERE/'cache/model.json';net=HERE/'cache/epoch_100.pt'
    if sha(net.read_bytes())!=json.loads(ref.read_text())['sha']:raise ValueError('Unexpected filter file')
    return net
def fitted():
    p=EXTRA_DIR/'calibration/fit.json'
    if not p.is_file():p=HERE/'cache/width.json'
    cfg=json.loads(p.read_text())
    w=float(cfg['width'])
    if cfg['n']!=96 or not 0.<=w<=.048:raise ValueError('Training calibration missing')
    return w

def to_model(rgb):
    if rgb.shape[:2]not in ALLOWED or rgb.shape[2:]!=(3,)or rgb.dtype!=np.uint8:raise ValueError('expected 8-bit RGB, side length 256 or 512')
    a=torch.from_numpy(rgb)
    if rgb.shape[0]==512:return (a.permute(2,0,1).contiguous()[None].float()/255.).to(DEVICE)
    return a.to(DEVICE).float().permute(2,0,1).contiguous()[None]/255.

class Fast(Coder):
    def __init__(self,routes=ROUTES,decode_only=False,detector=DEVICE):
        super().__init__(Model('A'))
        if not torch.are_deterministic_algorithms_enabled():raise RuntimeError('set CE_STRICT=1 before launching')
        if not set(routes)<=set(ROUTES):raise ValueError('method')
        self.filter=load_filter(parameters(),DEVICE) if set(routes)&POST else None
        self.width=fitted() if set(routes)&ADJUST and not decode_only else None
        self.detector=detector
        self.net_pred=None
        if not decode_only and set(routes)&PREDICT:
            self.net_pred=read_net().to(detector)
            self.mu=torch.tensor([.485,.456,.406],device=detector)[None,:,None,None]
            self.std=torch.tensor([.229,.224,.225],device=detector)[None,:,None,None]
        self.saving=False
        self.correction=None
    @torch.no_grad()
    def mask(self,x):
        logits=self.net_pred((x.to(self.detector)-self.mu)/self.std,True)[1]
        return (F.interpolate(logits,x.shape[-2:],mode='bilinear',align_corners=False).sigmoid()>.5).float().to(DEVICE)
    def dist(self,h,q,dy):
        mean,scale,corr=super().dist(h,q,dy)
        if self.saving:self.correction=corr
        return mean,scale,corr
    @torch.no_grad()
    def send(self,x,c,route):
        if route not in ROUTES:raise ValueError(route)
        shape=tuple(x.shape[-2:])
        if shape not in ALLOWED or x.shape[:2]!=(1,3):raise ValueError('dimensions')
        if route in PREDICT and (c is None or c.shape!=(1,1,*shape)):raise ValueError('prediction missing')
        if route in ('Sharp','Feed','Unit'):
            from plain_edit import edit
            q,r=edit(self.m,x,c,None,route)
        else:
            y,z=self.m.enc(x,None)
            if route in ADJUST:
                from price_side import round_outside
                q=round_outside(y,c,self.width)
            else:q=y.round()
            r=z.round()
        self.saving=route in EXTRA or route in BLOCK
        try:
            raw=super().encode(q,r)
        finally:self.saving=False
        if shape!=(256,256):raw=raw[:4]+struct.pack('>2I',*shape)+raw[12:]
        if route in FOLD:
            original=luma(x)[0,0].cpu().numpy()
            core=c[0,0].cpu().numpy().astype(bool)
            return fold.wrap_fold(raw,fold.encode_fold(original,core,fold.PROFILE))
        if route not in EXTRA and route not in BLOCK:return raw
        # Reuse the encoder's parallel entropy prediction. No second analysis, no range decode of y.
        corr=self.correction
        self.correction=None
        yhat=self.net.g_s(q+.5*corr.tanh()).clamp(0.,1.)
        error=(luma(x)-luma(yhat))[0,0].cpu().numpy()
        if route in BLOCK:
            return attach(raw,block_side(error,c[0,0].cpu().numpy().astype(bool),20))
        side=pack_side(error,c[0,0].cpu().numpy().astype(bool),EXTRA[route])
        return wrap(raw,side,EXTRA[route])
    @torch.no_grad()
    def receive(self,blob,post=False):
        shape=dimensions(blob)
        if shape not in ALLOWED:raise ValueError('Unsupported frame dimensions')
        side=None
        if blob[:4]==fold.MAGIC:
            if post:raise ValueError('FM24 uses its own decoder. Disable the postfilter.')
            raw,side=fold.parts_fold(blob)
        elif blob[:4]==BASE:raw=blob;d=m=None
        elif blob[:4]==MAGIC:raw,d,m=separate(blob)
        else:raw,d,m=unwrap(blob)
        dims,hyper,head,z,y=wire.frame_unpack(raw)
        if hyper!=tuple(i//64 for i in shape) or not head or not z or not y:
            raise ValueError('Unsupported payload')
        if shape==(256,256):pic=super().decode(raw)[2]
        else:pic=wire.decode(self.net,raw,MODE,self.tmp)[1]
        x=luma(pic)
        if side is not None:
            y=x[0,0].cpu().numpy()
            delta,_=fold.restore(side,y,fold.PROFILE)
            return np.clip(y+delta,0.,255.)
        if d is not None:
            dt,s=[torch.as_tensor(t,device=DEVICE,dtype=torch.float32)[None,None]for t in (d,m)]
            x=self.filter(x,dt,s) if post else (x+dt).clamp(0.,255.)
        elif post:x=self.filter(x)
        return x[0,0].cpu().numpy()
    @torch.no_grad()
    def packet(self,rgb,route):
        x=to_model(rgb)
        c=self.mask(x)if route in PREDICT else None
        return self.send(x,c,route),c
