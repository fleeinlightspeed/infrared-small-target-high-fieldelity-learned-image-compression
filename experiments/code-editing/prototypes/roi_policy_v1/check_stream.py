"""FLX1 interface smoke test. Random backbone and synthetic inputs, never a quality result."""
import argparse
from pathlib import Path

import torch
from eval_frames import choices
from base import DEVICE,FrequencyAwareTransFormer,augment,analyze
from pack import Coder
from policy import ROIPolicy
from search_student import ftic_state


class Fixture:
    # The coder dispatches on the original A/L architecture. This fixture has no
    # trained backbone and does not call the checkpoint loader.
    name='L'

    def __init__(self):
        self.net=FrequencyAwareTransFormer()
        augment(self.net,'D')
        self.net.eval().requires_grad_(False).to(DEVICE)
        self.eb=self.net.entropy_bottleneck
        self.eb.update(force=True)
        self.med=self.eb._get_medians().unsqueeze(0)

    def enc(self,x,box):
        y,z=analyze(self.net,x,box)
        return y,z-self.med


@torch.no_grad()
def run(checkpoint):
    torch.manual_seed(1729)
    m=Fixture()
    coder=Coder(m)
    x=torch.rand((1,3,256,256),device=DEVICE)
    core=torch.zeros_like(x[:,:1])
    core[:,:,135:137,144:147]=1
    box=torch.zeros_like(core)
    box[:,:,128:145,137:154]=1
    model=ROIPolicy().eval().to(DEVICE)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint,map_location=DEVICE,weights_only=True))
    calls=[]
    hook=m.net.g_s.register_forward_pre_hook(lambda *args:calls.append(1))
    try:
        variants={f'steps{steps}':(model,steps) for steps in (1,8,32)}
        outputs,z=choices(m,coder,x,core,box,variants)
        state,r=ftic_state(m,x,core,box)
        assert r.equal(z) and state.q.equal(outputs['L'][1])
        assert not calls, 'Image reconstruction used during decision'
    finally:
        hook.remove()
    # Verify both before and after the length guard. Rebuild each trial from
    # its action list without the policy and check every integer after decoding.
    base=outputs['L'][0]
    edited=0
    for key,(frame,q,info) in outputs.items():
        assert frame[:4]==b'FLX1' and len(frame)<=len(base)
        trial_q=state.q.contiguous().clone()
        for pos,delta in info['action_list']:
            trial_q.view(-1)[pos]+=delta
            edited+=1
        trial=coder.encode(trial_q,r)
        trial_back,trial_r,_,_,_=coder.decode(trial)
        assert trial_back.equal(trial_q) and trial_r.equal(r)
        assert frame==(trial if len(trial)<=len(base) else base)
        decoded,hyper,_,_,_=coder.decode(frame)
        assert decoded.equal(q) and hyper.equal(z)
    if checkpoint:
        assert edited>0
    print('PASS. Synthetic interface check only. Zero image synthesis calls during policy inference.')
    print('FLX1 trial and final indices verified, including hyperlatent. Edit count across caps:',edited)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path)
    run(p.parse_args().checkpoint)
