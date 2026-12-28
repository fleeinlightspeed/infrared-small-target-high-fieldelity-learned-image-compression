"""Control for channel lock, spatial location and step count, vary edit sign only."""
import torch
import policy as p

@torch.inference_mode()
def check():
    torch.manual_seed(135)
    torch.set_num_threads(1)
    model=p.ROIPolicy().eval()
    x=torch.rand(1,1,256,256)
    roi=torch.zeros_like(x)
    roi[0,0,149,178]=1
    y=torch.randn(1,320,16,16)
    y[0,217,9,11]=3.1
    inp=p.Inputs(x,roi,y,y.round(),y*.5,y.abs()+.01)
    sc=model.prepare(inp)
    i=217*256+9*16+11
    feedback=[]
    area_scores=[]
    symbol_scores=[]
    h1=model.edit_map.register_forward_pre_hook(lambda m,inputs:feedback.append(inputs[0].clone()))
    h2=model.route.register_forward_hook(lambda m,inputs,out:area_scores.append(out.clone()))
    h3=model.symbol.register_forward_hook(lambda m,inputs,out:symbol_scores.append(out.clone()))
    def step(index,sign):return p.Move(torch.tensor([index]),torch.tensor([sign]))
    for sign in (-1,1):
        a=model.step(sc,p.start(sc),forced=step(i,sign))
        assert a.state.q[0,217,9,11].item()==3+sign
        assert torch.equal(a.state.q,sc.q+a.state.edits)
        # Fix the second location to compare scores for the same set of channels.
        b=model.step(sc,a.state,forced=step(61*256+9*16+11,-1))
        assert b.state.q[0,217,9,11].item()==3+sign
        assert b.state.q[0,61,9,11].item()==sc.q[0,61,9,11].item()-1
        assert a.state.q[0,61,9,11].item()==sc.q[0,61,9,11].item()
        assert sc.q[0,217,9,11].item()==3
        assert feedback[-1][0,217,9,11].item()==sign
    for h in (h1,h2,h3):h.remove()
    assert torch.equal(feedback[1][:,320:],feedback[3][:,320:])
    assert (feedback[1][:,:320]!=feedback[3][:,:320]).sum()==1
    assert torch.equal(area_scores[0],area_scores[2])
    assert torch.equal(symbol_scores[0],symbol_scores[2])
    idx=[j for j in range(320) if j!=217]
    assert not torch.equal(symbol_scores[1][:,idx,:],symbol_scores[3][:,idx,:])
    print('Passed: q=3 -> 2 or 4. Same locked index and budget. Next scores differ for eligible symbols.')
if __name__=='__main__':check()
