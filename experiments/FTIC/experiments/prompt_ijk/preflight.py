from train import model,images,get_image,HERE,torch,sys
from modulation import analyze,synthesize

torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32=True
with torch.no_grad():
    x=get_image(images('train')[0])[None].float().cuda()/255
    roi=torch.zeros_like(x[:,:1])
    roi[:,:,100:116,100:116]=1.
    net=model('A').eval()
    ref=net(x)
    del net
    for g in 'IJK':
        net=model(g).eval()
        out=net(x,roi)
        for name,actual,expected in [('x',out['x_hat'],ref['x_hat']),('y',out['para']['y'],ref['para']['y']),
                                    ('py',out['likelihoods']['y'],ref['likelihoods']['y']),
                                    ('pz',out['likelihoods']['z'],ref['likelihoods']['z'])]:
            torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6)
        print(g,'identity OK',sum(p.numel() for p in net.prompts.parameters()))
        for par in net.prompts.gates: par.fill_(.01)
        diff=float((net(x,roi)['para']['y']-net(x,roi*0)['para']['y']).abs().max())
        assert diff>0
        print(g,'prompt effect',diff)
        del net
