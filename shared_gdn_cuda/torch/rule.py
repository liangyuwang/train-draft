"""Direct native counterpart of the supported official FLA GDN operator branch.

Q/K are supplied as-is; g is log-decay; beta is already activated. No implicit
L2 normalization, sigmoid, projection, convolution, norm or residual is added.
Layout: q/k [B,T,H,K], v [B,T,H,V], g/beta [B,T,H], state [B,H,K,V].
"""
from __future__ import annotations
import math
import torch
from torch.autograd.function import once_differentiable
from .module import load_extension


class _NativeRule(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,g,beta,initial,scale,chunk_size):
        output,final,checkpoints=load_extension().rule_forward(
            q,k,v,g,beta,initial,scale,chunk_size,True)
        ctx.save_for_backward(q,k,v,g,beta,initial,checkpoints)
        ctx.scale,ctx.chunk_size=scale,chunk_size
        ctx.set_materialize_grads(False)
        return output,final

    @staticmethod
    @once_differentiable
    def backward(ctx,do,dht):
        q,k,v,g,beta,initial,checkpoints=ctx.saved_tensors
        if do is None:
            do=torch.zeros_like(v)
        if dht is None:
            dht=torch.zeros_like(initial)
        gradients=load_extension().rule_backward(
            q,k,v,g,beta,initial,checkpoints,do.contiguous(),dht.contiguous(),ctx.scale,ctx.chunk_size)
        return tuple(grad if needed else None for grad,needed in zip(gradients,ctx.needs_input_grad[:6]))+(None,None)


def native_rule(q,k,v,g,beta,initial=None,scale=None,chunk_size=64):
    if q.ndim!=4 or k.shape!=q.shape or v.ndim!=4 or v.shape[:3]!=q.shape[:3]:
        raise ValueError("q/k need [B,T,H,K], v [B,T,H,V] with identical B,T,H")
    if min(q.shape[0],q.shape[2],q.shape[3],v.shape[3])<1:
        raise ValueError("batch/head/channel dimensions must be positive")
    if g.shape!=q.shape[:3] or beta.shape!=g.shape:
        raise ValueError("g and beta need [B,T,H]")
    if not q.is_cuda or q.dtype not in (torch.float32,torch.float64):
        raise ValueError("native rule requires CUDA FP32/FP64; BF16 is not implemented")
    if initial is None:
        initial=q.new_zeros((q.shape[0],q.shape[2],q.shape[3],v.shape[3]))
    if tuple(initial.shape)!=(q.shape[0],q.shape[2],q.shape[3],v.shape[3]):
        raise ValueError("initial state needs [B,H,K,V]")
    tensors=(q,k,v,g,beta,initial)
    if any(t.device!=q.device or t.dtype!=q.dtype for t in tensors):
        raise ValueError("all rule tensors must share device and dtype")
    if chunk_size<1:
        raise ValueError("chunk_size must be positive")
    scale=float(q.shape[-1]**-0.5 if scale is None else scale)
    if not math.isfinite(scale):
        raise ValueError("scale must be finite")
    tensors=tuple(t.contiguous() for t in tensors)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return _NativeRule.apply(*tensors,scale,int(chunk_size))
    output,final,_=load_extension().rule_forward(*tensors,scale,int(chunk_size),False)
    return output,final
