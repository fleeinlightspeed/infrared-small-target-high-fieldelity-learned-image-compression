"""B3 only. Refit the change estimator between epochs, never inside an actor update."""
import json

import torch
from torch.nn.utils import clip_grad_norm_

from reduced_delta import delta_features


class Auxiliary:
    """One pass over fresh suffixes, supervised on true change from the L anchor.

    The input anchor remains a prediction, even while training this refiner.
    Only the target uses the real difference, never the model inputs.
    """
    def __init__(self,bank):
        if bank.one:
            raise ValueError('B3 is an all-predicted policy')
        self.bank=bank
        self.net=bank.delta
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=1.e-5,weight_decay=0.)
        self.gen=torch.Generator(device=next(self.net.parameters()).device).manual_seed(122811)
        self.data=[]

    def state(self):
        return dict(opt=self.opt.state_dict(),gen=self.gen.get_state(),model=self.net.state_dict())

    def restore(self,state):
        self.net.load_state_dict(state['model'])
        self.opt.load_state_dict(state['opt'])
        self.gen.set_state(state['gen'].cpu())

    def start_epoch(self):
        assert not self.data
        self.net.eval().requires_grad_(False)

    @torch.no_grad()
    def observe(self,start,truth,p,idx,error):
        k=len(idx)
        t=start.initial
        expand=lambda x:x.expand(k,*x.shape[1:])
        v=delta_features(expand(t.q),expand(t.corr),expand(start.scene.state.y),
                      expand(start.x),expand(t.error),p.q[idx],p.corr[idx],*self.bank.templates[:2])
        core=start.masks[:,0]
        xy=torch.multinomial(core.flatten(),k,replacement=True,generator=self.gen)
        def axis(location):
            corner=(location-torch.randint(10,38,(k,),generator=self.gen,
                                          device=v.device)).clamp(0,208)
            return corner[:,None]+torch.arange(48,device=v.device)
        y,x=axis(xy//256),axis(xy%256)
        target=(error-truth.error)[:,None]
        all_fields=torch.cat([v,target,expand(start.masks[:,[0,2]])],1)
        patch=all_fields.permute(0,2,3,1)[torch.arange(k,device=v.device)[:,None,None],
                                          y[:,:,None],x[:,None,:]]
        self.data.append(patch.half())

    def end_epoch(self,ep,out):
        # Same robust change loss and detached variance calibration as fit_reduced_delta.py.
        if not self.data:
            raise ValueError('No supervised suffixes')
        items=torch.cat(self.data).permute(0,3,1,2)
        self.data.clear()
        order=torch.randperm(len(items),device=items.device,generator=self.gen)
        losses=[]
        self.net.train().requires_grad_(True)
        for ix in order.split(32):
            batch=items[ix].float()
            pred,var=self.net(batch[:,:16])
            diff=(pred-batch[:,16:17]).square()
            weight=1+4*batch[:,17:18]+batch[:,18:19]
            nll=diff.detach()/(var+.0025)+(var+.0025).log()
            loss=(weight*((diff+.0025).sqrt()+.15*diff+.025*nll))[:,:,6:-6,6:-6].mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(self.net.parameters(),1.,error_if_nonfinite=True)
            self.opt.step()
            losses.append(loss.detach())
        self.opt.zero_grad(set_to_none=True)
        self.net.eval().requires_grad_(False)
        record=dict(crops=len(items),epoch=ep,steps=len(losses),mean_loss=float(torch.stack(losses).mean()))
        (out/f'auxiliary-{ep:02d}.json').write_text(json.dumps(record,allow_nan=False))
        print('Auxiliary',record,flush=True)
