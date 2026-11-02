"""Zero-temperature occupied projector with only occupied/virtual derivatives."""
import torch
class OccupiedProjector(torch.autograd.Function):
 @staticmethod
 def forward(ctx,h,nocc):
  e,u=torch.linalg.eigh((h+h.T)/2)
  if float(e[nocc]-e[nocc-1])<1e-7:raise RuntimeError('Occupied/virtual gap below 1e-7 Ha; stop, do not silently regularize')
  ctx.save_for_backward(e,u);ctx.nocc=nocc
  return 2*u[:,:nocc]@u[:,:nocc].T
 @staticmethod
 def backward(ctx,g):
  e,u=ctx.saved_tensors;n=ctx.nocc
  divided=torch.zeros_like(g);block=2/(e[:n,None]-e[None,n:]);divided[:n,n:]=block;divided[n:,:n]=block.T
  gu=u.T@((g+g.T)/2)@u
  return u@(gu*divided)@u.T,None

def density_loss(h,si,target_p,nocc):
 p=OccupiedProjector.apply(si@((h+h.T)/2)@si,nocc)
 # Constant target-projector RMS normalization, identical for C and D.
 return (p-target_p).square().mean()/(4*nocc/h.shape[0]**2)
