"""Optional differentiable observation ablation. No gradients enter the policy."""
import torch

from dynamic_geometry import blocks
from search import luma


def sensitivity(net,scene,masks,with_rate):
    s,dy = scene.state,scene.dy
    with torch.enable_grad():
        v = s.q.detach().requires_grad_(True)
        y = v*dy
        mu,sd,corr = net.tca(scene.h,y)
        rec = net.g_s(y+.5*corr.tanh()).clamp(0.,1.)
        err = luma(rec)-luma(s.image)
        weights = masks*s.q.new_tensor([.8,.18,.02,.002])[None,:,None,None]
        g, = torch.autograd.grad((err.square()*weights.sum(1)).sum(),v,retain_graph=with_rate)
        context = None
        if with_rate:
            likelihood = net._likelihood(s.q.detach(),sd/dy,mu/dy)
            bits = -likelihood.clamp_min(1/65536).log2()
            rate = (blocks(bits).sum((2,3))*blocks(s.q).ne(0).any((2,3))).sum()
            context, = torch.autograd.grad(rate,v)
    return err.detach(),g,context
