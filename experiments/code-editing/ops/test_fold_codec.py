"""Confirm exactly zero encoder-side synthesis calls, equal lengths and the same main files."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fast_codec import *
from unittest.mock import patch

@torch.no_grad()
def run():
    if DEVICE=='cuda':
        from direct_a import memory_bound
        memory_bound()
    with patch('fast_codec.fitted',return_value=.008):
        model=Fast(['A','Slim','Fold','BudgetFold'])
    for sub,name in [('correction/train.zip','000004.png'),('native/raw.zip','XDU448.png')]:
        with zipfile.ZipFile(HERE/'inputs'/sub)as z,Image.open(io.BytesIO(z.read(name)))as im:
            x=to_model(np.array(im.convert('RGB')))
        mask=model.mask(x)
        assert mask.any()
        sends=[]
        for anchor,scheme in [('A','Fold'),('Slim','BudgetFold')]:
            def forbid(*args):raise AssertionError('unexpected synthesis')
            hook=model.net.g_s.register_forward_pre_hook(forbid)
            try:
                base=model.send(x,mask,anchor)
                data=model.send(x,mask,scheme)
            finally:hook.remove()
            raw,side=fold.parts_fold(data)
            assert raw==base and side==fold.encode_fold(luma(x)[0,0].cpu().numpy(),mask[0,0].cpu().numpy().astype(bool),fold.PROFILE)
            sends.append(side)
            y=model.receive(base)
            d,sites=fold.restore(side,y,fold.PROFILE)
            out=model.receive(data)
            assert np.array_equal(out,np.clip(y+d,0.,255.)) and np.array_equal(y[sites==0],out[sites==0])
            width=5 if len(y)==256 else 6
            assert len(data)-len(raw)==1+width*side[-1]
            print('checked',name,scheme,len(raw),len(data),int(sites.sum()),sha(data),flush=True)
        assert sends[0]==sends[1]
if __name__=='__main__':run()
