"""CPU wiring test only. Random weights and a synthetic image, real FLX1 coding."""
from eval_reduced_dynamic import encode, Coder, check_frame, torch
from base import Model, FrequencyAwareTransFormer, augment, LowerBound
from dynamic_spatial import SpatialWorld
from dynamic_policy import DynamicActor
from dynamic_codec import Options


@torch.no_grad()
def run():
    torch.manual_seed(917)
    torch.set_num_threads(2)
    model = Model.__new__(Model)
    model.name = 'L'
    net = model.net = FrequencyAwareTransFormer()
    augment(net, 'D')
    net.eval().requires_grad_(False)
    model.eb = net.entropy_bottleneck
    model.eb.update(force=True)
    model.med = model.eb._get_medians().unsqueeze(0)
    model.ybound = LowerBound(1./65536)
    model.zbound = LowerBound(1e-9)
    model.sbound = LowerBound(.01)
    actor = DynamicActor().eval()
    for p in actor.parameters():
        p.zero_()
    actor.move.bias.fill_(2)
    maps = torch.randn(320,64,64)*.05
    templates = maps, torch.zeros_like(maps), SpatialWorld().eval()
    methods = {key:(actor,Options(steps=n,rounds=r,spatial=True),templates)
               for key,n,r in [('S24',24,1),('R2',32,2),('R4',32,4)]}
    x = torch.rand(1,3,256,256)
    c = torch.zeros_like(x[:,:1])
    c[:,:,108:119,104:115] = 1
    coder = Coder(model)
    output,z = encode(model,coder,methods,x,c,c,3)
    assert len(output)==13
    for key,(packet,q,info) in output.items():
        check_frame(coder,packet,q,z)
        print(key,info['reconstructions'],info['reason'],len(packet),flush=True)
    print('All 13 synthetic packets verified.')


if __name__=='__main__':
    run()
