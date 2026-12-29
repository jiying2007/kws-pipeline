"""Masked per-time diagonal student/teacher cross-correlation (posterior-space adaptation).
Not the full SSL representation loss. Keep an independent absolute-score anchor.
"""
import torch
def diagonal_crosscorr(student, teacher, mask, eps=1e-5):
    if student.shape!=teacher.shape or student.ndim!=3 or mask.shape!=student.shape[:2] or mask.dtype!=torch.bool:
        raise ValueError('geometry')
    if not torch.isfinite(student[mask]).all() or not torch.isfinite(teacher[mask]).all():
        raise ValueError('nonfinite visible inputs')
    w=mask[...,None].to(student.dtype);n=w.sum(0).clamp_min(1)
    a=torch.where(mask[...,None],student,torch.zeros_like(student))
    b=torch.where(mask[...,None],teacher,torch.zeros_like(teacher))
    a=(a-a.sum(0)/n)*w;b=(b-b.sum(0)/n)*w
    av=(a*a).sum(0)/n;bv=(b*b).sum(0)/n;cov=(a*b).sum(0)/n
    valid=(n>=3)&(bv>eps)
    if not valid.any():return student[mask].sum()*0
    rho=cov/torch.sqrt((av+eps)*(bv+eps))
    return ((1-rho[valid])**2).mean()
