"""Cross-renderer paired relational distillation; no raw audio or labels.

The NumPy reference is a fixture oracle. Torch is imported only for the
optional differentiable training function. Pair direction needs two clips;
this module is not a wake-word detector or source admission mechanism.
"""
from __future__ import annotations
import numpy as np


def gram_mask(sources, lexical_keys):
    if len(sources) != len(lexical_keys) or len(sources) < 2:
        raise ValueError("invalid pair roster")
    n = len(sources)
    mask = np.array([[i < j and sources[i] != sources[j] and lexical_keys[i] != lexical_keys[j]
                      for j in range(n)] for i in range(n)], dtype=bool)
    if not mask.any():
        raise ValueError("no cross-renderer cross-lexical edges")
    return mask


def numpy_directions(hidden, lengths, pair_indices):
    h = np.asarray(hidden, dtype=np.float64)
    lengths = np.asarray(lengths); ix = np.asarray(pair_indices)
    if h.ndim != 3 or not np.isfinite(h).all() or lengths.shape != (h.shape[0],):
        raise ValueError("invalid hidden sequence")
    if not np.issubdtype(lengths.dtype, np.integer) or np.any(lengths < 1) or np.any(lengths > h.shape[1]):
        raise ValueError("invalid sequence lengths")
    if ix.ndim != 2 or ix.shape[1] != 2 or not np.issubdtype(ix.dtype, np.integer) or np.any(ix < 0) or np.any(ix >= len(h)):
        raise ValueError("invalid pair indices")
    if len(np.unique(ix)) != ix.size:
        raise ValueError("duplicate or self-pair indices")
    f = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-12)
    pooled = np.stack([a[:l].mean(0) for a,l in zip(f,lengths)])
    d = pooled[ix[:,0]]-pooled[ix[:,1]]
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)


def torch_directions(hidden, lengths, pair_indices):
    import torch
    import torch.nn.functional as F
    if hidden.ndim != 3 or not torch.isfinite(hidden).all() or lengths.shape != (hidden.shape[0],):
        raise ValueError("invalid hidden sequence")
    if lengths.dtype not in (torch.int32, torch.int64) or torch.any(lengths < 1) or torch.any(lengths > hidden.shape[1]):
        raise ValueError("invalid sequence lengths")
    if (pair_indices.ndim != 2 or pair_indices.shape[1] != 2
            or pair_indices.dtype not in (torch.int32,torch.int64)
            or torch.any(pair_indices < 0) or torch.any(pair_indices >= hidden.shape[0])):
        raise ValueError("invalid pair indices")
    if torch.unique(pair_indices).numel() != pair_indices.numel():
        raise ValueError("duplicate or self-pair indices")
    mask = torch.arange(hidden.shape[1],device=hidden.device)[None,:] < lengths[:,None]
    f = F.normalize(hidden,dim=-1,eps=1e-12)
    pooled = (f * mask[...,None]).sum(1) / lengths[:,None].to(f.dtype)
    d = pooled[pair_indices[:,0]]-pooled[pair_indices[:,1]]
    return F.normalize(d,dim=-1,eps=1e-12)


def torch_gram_loss(directions, teacher_gram, mask):
    import torch
    n=directions.shape[0]
    if directions.ndim!=2 or teacher_gram.shape!=(n,n) or mask.shape!=(n,n) or mask.dtype!=torch.bool or not mask.any():
        raise ValueError("invalid gram loss contract")
    if not torch.isfinite(directions).all() or not torch.isfinite(teacher_gram).all():
        raise ValueError("nonfinite gram")
    student=directions@directions.T
    return ((student-teacher_gram.detach())[mask]**2).mean()


def self_test():
    import torch
    x=torch.tensor([[[1.,0.],[0.,1.],[5.,-1.]],
                    [[0.,1.],[1.,1.],[-3.,2.]],
                    [[1.,1.],[2.,0.],[0.,3.]],
                    [[-1.,0.],[0.,1.],[4.,3.]]],requires_grad=True)
    lengths=torch.tensor([2,2,3,2]);idx=torch.tensor([[0,1],[2,3]])
    d=torch_directions(x,lengths,idx)
    oracle=numpy_directions(x.detach().numpy(),lengths.numpy(),idx.numpy())
    np.testing.assert_allclose(d.detach().numpy(),oracle,atol=1e-6)
    target=torch.zeros(2,2,requires_grad=True);mask=torch.tensor(gram_mask(["a","b"],["one","two"]))
    loss=torch_gram_loss(d,target,mask);loss.backward()
    if target.grad is not None or x.grad is None or not torch.count_nonzero(x.grad) or torch.count_nonzero(x.grad[0,2]) or torch.count_nonzero(x.grad[1,2]) or torch.count_nonzero(x.grad[3,2]):
        raise ValueError("gradient or padding contract failed")
    return True


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--self-test",action="store_true",required=True)
    p.parse_args()
    print("PASS: Torch/NumPy direction parity, masked gradient and detached target" if self_test() else "FAIL")
