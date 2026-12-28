"""Numerical parity on 256 and geometry checks for 512 native FTIC-L."""
import torch
import torch.nn.functional as F

from test_dynamic_codec import Frozen, Options, Scene, State, make_table
from action_bank import propose
from dynamic_geometry import bit_count, block_header, local_templates, propose_blocks
from impulse import channel_header_bits, pack_support, pad_support
from seq_reinforce import estimated_bits
from template_world import estimates, convolutional_gradient


def test(side):
    net = Frozen()
    dim = side*16
    q = torch.randn(1,8,side,side).round()
    q[0,0] = 0
    q[0,1].flatten()[:256] = 0
    mask = torch.zeros(1,1,dim,dim)
    mask[:,:,-12:,-20:] = 1
    mask[:,:,24:27,16:19] = 1
    image = torch.rand(1,3,dim,dim)
    s = State(q+.4*torch.rand_like(q),q,torch.randn_like(q),q.abs()+1,image,mask,mask)
    masks = mask.expand(1,3,dim,dim)
    err = torch.randn(1,dim,dim)
    maps,std = torch.randn(8,64,64),torch.rand(8,64,64)
    grad = convolutional_gradient(err,masks,maps)
    actions = propose_blocks(net,s,grad,128,16)
    if side==16:
        old = propose(net,s,grad,128,16)
        assert all(old[k].equal(v) for k,v in actions.items())
        assert bit_count(net,s).equal(estimated_bits(net,s))
    else:
        value = -net._likelihood(q,s.sigma,s.mu).log2().reshape(-1,256)
        live = q.reshape(-1,256).ne(0).any(-1)
        expected = (value.sum(1)*live).sum()+live.view(-1,4).any(-1).sum()*4
        torch.testing.assert_close(bit_count(net,s)[0],expected)
    ids,delta = actions['ids'],actions['delta']
    h = block_header(q,ids,delta)[None]
    support = pad_support([pack_support(err,masks)])
    raw = {k:v[None] for k,v in actions.items()}
    e,embedded = local_templates(support,raw,h,maps,std,side)
    assert (embedded['ids']//256).equal(ids[None]//(side*side))
    if side==16:
        assert channel_header_bits(q,ids,delta).equal(h[0])
        original = estimates(support,raw,torch.zeros_like(h),h,maps,std)
        for a,b in zip(e,original):
            assert a.equal(b)
    # Compare full-image convolution and the sparse response for the same move.
    torch.testing.assert_close(e.alignment,e.slope,atol=3.e-4,rtol=1.e-4)
    initial = Scene(b'FLX1',s,q,q,q*0,1.,0.)
    obs = make_table(net,initial,Options(),(maps,std,None))
    assert obs.ids.shape==(1,144) and obs.ids.max()<q.numel()
    assert torch.isfinite(obs.distortion.first).all()
    taken = torch.zeros_like(q,dtype=torch.bool)
    taken.flatten()[obs.ids[obs.valid][:30]] = True
    for kind in ('tail','project','detail'):
        cfg = Options(extension=kind,reveal=0,rounds=2)
        big = make_table(net,initial,cfg,(maps,std,None),used=taken)
        kept = big.ids[big.valid]
        assert big.ids.size(1)==272 and len(kept)==len(kept.unique())
        assert not taken.flatten()[kept].any() and torch.isfinite(big.distortion.first).all()
    for strategy in ('norm','mixed','ratio','net','uncertain'):
        obs = make_table(net,initial,Options(proposal=strategy),(maps,std,None))
        kept = obs.ids[obs.valid]
        assert len(kept)==len(kept.unique()) and torch.isfinite(obs.distortion.first).all()
        assert obs.delta[obs.valid].abs().eq(1).all()


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(123)
    for side in (16,32):
        test(side)
    print('Parity, block costs and sparse/full response coordinates agree on both lattices.')
