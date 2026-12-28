"""Sparse-patch parity, geometry, and gradients in the optional calibrator."""
import torch

from dynamic_geometry import local_templates
from dynamic_spatial import SpatialWorld, image_features, patches, predict
from impulse import SparseSupport
from template_world import TemplateWorld, bank


def run(side):
    width = side*16
    torch.manual_seed(991)
    torch.set_num_threads(2)
    n,k,p = 2,6,8
    sig = torch.rand(320,64,64)
    maps = torch.randn_like(sig)
    masks = torch.ones(n,3,p,dtype=torch.bool)
    masks[:,:,-2:] = False
    y = torch.randn(n,width,width)*5+128
    pixel = torch.tensor([[0,1,width-1,width*width-1,2*width+1,9*width+3,0,0]]).expand(n,-1)
    support = SparseSupport(pixel,masks,torch.randn(n,p))
    ids = torch.tensor([0,side-1,side**2-1,side**2,side**2*42,320*side**2-1]).expand(n,-1)
    delta = torch.tensor([1,-1,-1,1,1,-1]).expand(n,-1).float()
    actions = dict(ids=ids,delta=delta,feature=torch.rand(n,k,11))
    header = torch.zeros(n,k)
    core = TemplateWorld()
    model = SpatialWorld()
    model.load_state_dict(core.state_dict(),strict=False)
    e,embedded = local_templates(support,actions,header,maps,sig,side)
    features = image_features(y,support)
    torch.testing.assert_close(features[:,0,5],torch.zeros(n))
    local = patches(support,actions,e,maps,side)
    assert features.shape==(n,p,21) and local.shape==(n,k,p,6)
    torch.testing.assert_close(local[...,0],(e.template*2).asinh())
    torch.testing.assert_close(local[0,0,0,2],((maps[0,23,24]-maps[0,24,24])*2).asinh())
    parts = model(support,embedded,e,features,local)
    old = core(support,embedded,e)
    torch.testing.assert_close(parts,old)
    pred = predict(support,actions,header,(maps,sig,model),side,y)
    if side==16:
        target = bank(support,actions,header,header,(maps,sig,core))
        torch.testing.assert_close(pred,target)
    parts[0].square().mean().backward()
    assert model.mixer[-1].weight.grad.abs().sum()>0
    assert all(v.grad is None or v.grad.isfinite().all() for v in model.parameters())
    with torch.no_grad():
        model.mixer[-1].weight.fill_(.12)
    v = predict(support,actions,header,(maps,sig,model),side,y)
    for field in ('linear','gram'):
        assert (v[field][:,:3]-pred[field][:,:3]).abs().max()>1.e-4
        torch.testing.assert_close(v[field][:,3],pred[field][:,3])
    torch.testing.assert_close(v['rate'],pred['rate'])


if __name__=='__main__':
    run(16)
    run(32)
    print('Spatial calibration recovers previous observation at initialization on both lattices.')
