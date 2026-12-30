"""CPU geometry, training and decoder-independence checks for the matched predictor."""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from fit_reduced_match import crop,transform,validate
from reduced_latent import signal,symbols
from reduced_match import MatchedProxy,matched,project
from reduced_proxy import load_proxy
from search import luma


def test():
    torch.set_num_threads(3)
    torch.manual_seed(1235)
    maps=torch.randn(320,64,64)*.04
    detail=torch.randn(1,2,256,256)
    phi=torch.nn.functional.normalize(maps.flatten(1),dim=1).view_as(maps)
    latents=torch.randn(1,2,320,16,16)*.3
    lhs=(matched(detail,maps).permute(0,4,1,2,3)*latents).sum()
    rhs=(project(latents,phi,(256,256))*detail).sum()
    torch.testing.assert_close(lhs,rhs,atol=.002,rtol=2.e-5)
    y=torch.randn(1,320,16,16)*.4
    corr=y*.15
    core=torch.zeros(1,1,256,256)
    core[:,:,100:105,137:142]=1.
    image=torch.rand(1,3,256,256)
    box=torch.nn.functional.max_pool2d(core,15,1,7)
    for view in (0,1,4,11,16,31):
        img,c,b=transform((image,core,box),view)
        assert img.shape==image.shape and c.shape==b.shape==core.shape
        assert torch.isfinite(img).all() and 0<=img.min() and img.max()<=1
    scene=SimpleNamespace(corr=corr,state=SimpleNamespace(y=y,q=y.round(),mu=.3*y,sigma=y.abs(),
                                                         image=image,core=core,box=box))
    states=symbols(y,y.round(),.3*y,y.abs(),corr)
    context=signal(luma(image)[:,None],core,box)
    net=MatchedProxy().eval()
    pixels,fields=net.prepare(context,states,maps)
    out=net(pixels,fields,maps)
    torch.testing.assert_close(out,pixels[:,6:7])
    truth=torch.randn_like(out)
    full=torch.cat([pixels,truth],1)
    patch,grid=crop(full,fields)
    assert patch.shape==(1,8,64,64) and grid.shape==(1,320,8,8,9)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001)
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        pred=net(patch[:,:7],grid,maps)
        loss=(pred-patch[:,7:8]).square().mean()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        assert all(p.grad is None for p in net.anchor.parameters())
        opt.step()
    # A centered, haloed training crop reproduces the corresponding full-image interior.
    with torch.no_grad():
        whole=net(pixels,fields,maps)
        part=net(pixels[:,:,96:160,112:176],fields[:,:,4:12,5:13],maps)
        torch.testing.assert_close(whole[:,:,112:144,128:160],part[:,:,16:-16,16:-16],
                                   atol=.0001,rtol=.0001)
        scores=validate(net,[(full,fields)],maps)
        assert scores['core']['relative_mse']>0 and scores['box']['relative_mse']>0
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'proxy.pt'
            torch.save(dict(kind='matched',state=net.state_dict()),p)
            estimate=load_proxy(p,'cpu')
            # Neither the scene nor the predictor holds a codec or a decoder.
            torch.testing.assert_close(estimate(scene,maps),whole[:,0])
    print('Matched projections, crop alignment, gradients, frozen prior and standalone estimation OK')


if __name__=='__main__':
    test()
