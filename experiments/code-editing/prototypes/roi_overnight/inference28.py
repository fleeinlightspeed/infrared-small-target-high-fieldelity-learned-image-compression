"""Greedy FTIC-L encoder call. No teacher, reward code or decoder search.

The caller provides the frozen Model('L'), its Coder, the input image, the
detector's binary mask and the corresponding expanded encoder box. See
roi_policy_v1/eval_frames.py for the full timed evaluation harness.
"""
from dataclasses import dataclass
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'roi_markov'))
from markov import Inputs,from_checkpoint
from halt import PrefixPolicy


@dataclass(frozen=True)
class Encoding:
    packet:bytes
    attempts:int
    applied:int
    baseline_bytes:int
    trial_bytes:int
    reverted:bool


def load_policy(path,device='cpu'):
    model=from_checkpoint(Path(path),device)
    if not isinstance(model,PrefixPolicy):
        raise ValueError('Expected a complete action policy with the learned STOP head.')
    return model


@torch.no_grad()
def edit(policy,image,roi,y,mu,sigma,max_edits=32):
    if y.shape!=(1,320,16,16) or roi.shape!=(1,1,256,256):
        raise ValueError('Use a single 256 by 256 example at a time.')
    # Only the encoder has access to the image. This actor reads the predicted
    # mask, y, the original integers and the original entropy parameters.
    inputs=Inputs(image,roi,y,y.round(),mu,sigma)
    q,actions=policy.rollout(inputs,max_edits)
    trace=[(int(a.index[0]),int(a.delta[0])) for a in actions if int(a.delta[0])]
    return q,trace


def reject_synthesis(*args):
    raise RuntimeError('The synthesis transform is not used by this encoder.')


@torch.no_grad()
def encode(model,coder,policy,image,roi,box,max_edits=32):
    if model.name!='L' or coder.m is not model:
        raise ValueError('Use a matching FTIC-L model and coder.')
    guard=model.net.g_s.register_forward_pre_hook(reject_synthesis)
    try:
        y,v=model.enc(image,box)
        z=v.round()
        q0=y.round()
        baseline=coder.encode(q0,z)
        h=z+model.med
        context=torch.cat((model.net.h_mean_s(h),model.net.h_scale_s(h)),1)
        mu,sigma,_=model.net.tca(context,q0)
        q,path=edit(policy,image,roi,y,mu,sigma,max_edits)
        trial=coder.encode(q,z) if path else baseline
        revert=len(trial)>len(baseline)
        packet=baseline if revert else trial
        if packet[:4]!=b'FLX1':
            raise ValueError('Expected a normal FTIC-L file.')
        return Encoding(packet,len(path),0 if revert else len(path),len(baseline),len(trial),revert)
    finally:
        guard.remove()
