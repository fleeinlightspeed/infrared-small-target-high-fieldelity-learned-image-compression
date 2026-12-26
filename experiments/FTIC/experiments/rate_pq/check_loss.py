"""Analytical checks for weighting, gate, identity, gradient, and flips."""
import torch
from guard import components,fields,guard_loss
from utils.flic6_finetune_helpers import TargetWeightedRDLoss
torch.manual_seed(0)
rd=TargetWeightedRDLoss(lmbda_bg=.013)
x=torch.zeros(2,3,16,16)
mask=torch.zeros(2,1,16,16,dtype=torch.bool)
for j in (1,5,9): mask[0,0,j,j:j+2]=1
mask[1,0,0,0]=1
roi=mask.float()
roi[0,0,5,:]=0
roi[0,0,1,2]=0
idx=components(mask)
y=torch.full_like(x,.3,requires_grad=True)
with torch.no_grad():
 y[0,:,1,1]=.5
 y[0,:,1,2]=.1
refs=torch.tensor([[.12,.01,.10],[.1,0.,0.]],requires_grad=True)
for dims in ([],[2],[3],[2,3]):
 z=y.flip(dims)
 out={'x_hat':z,'likelihoods':{'y':torch.tensor([.5])}}
 args=(rd,out,x,mask.flip(dims),roi.flip(dims),idx,dims,refs)
 dev,h,n=fields(z,x,roi.flip(dims),idx,dims)
 assert h.tolist()==[[True,False,True],[True,False,False]]
 assert n.tolist()==[[2,2,2],[1,0,0]]
 torch.testing.assert_close(dev,torch.tensor([[.13,.09,.09],[.09,0.,0.]]))
 zero,orig,_=guard_loss(*args,0)
 grad=lambda loss:torch.autograd.grad(loss,y,retain_graph=True)[0]
 torch.testing.assert_close(zero,orig['loss'])
 baseline=grad(orig['loss'])
 torch.testing.assert_close(grad(zero),baseline)
 loss,_,s=guard_loss(*args,1.)
 assert s[:3].tolist()==[4.,3.,1.] and s[3]>0
 diff=grad(loss)/baseline
 for j in (5,9): torch.testing.assert_close(diff[0,1,j,j],diff[0,1,0,0])
 assert diff[0,1,1,1]>diff[0,1,5,5] and torch.isfinite(diff).all()
 assert torch.autograd.grad(loss,refs,allow_unused=True,retain_graph=True)[0] is None
 nohit,_,s=guard_loss(rd,out,x,mask.flip(dims),torch.zeros_like(roi),idx,dims,refs,1.)
 assert not s[1:].any()
 torch.testing.assert_close(grad(nohit),baseline)
print('PASS flips, partial coverage, missing and padded targets, threshold, frozen reference, gradients, zero-alpha L equivalence')
