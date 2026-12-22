"""Prospective research-only quartet loss composition.

Not a trainer entry. Uses one batch of model logits for both terms, and one
candidate's unchanged [blank, 1, 2, 3] sequence. Call only after independently
verified admission and matched normalized feature/window registration.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from objective import ctc_scores, margin_from_scores, QuartetLoss

@dataclass(frozen=True)
class LossReadback:
    primary: torch.Tensor
    auxiliary: torch.Tensor
    total: torch.Tensor
    row_positive_nll_per_frame: torch.Tensor
    row_blank_nll_per_frame: torch.Tensor
    row_primary: torch.Tensor
    contrasts: QuartetLoss


def paired_loss(logits: torch.Tensor, lengths: torch.Tensor, *, arm: str,
                auxiliary_weight: float, margin: float,
                specificity_weight: float=1.0) -> LossReadback:
    """Same four-row primary in both arms; optional separate crossed objective.

    The historical pair trainer gives one positive and one negative equal
    weight. For a prospective quartet comparison preserve *total* positive
    weight 1/2 and negative weight 1/2 (each of three negatives receives 1/6).
    This is a prospective new arm pair, not equivalent to its historical
    update count. A fixed registered margin/weight is required for both arms.
    """
    if arm not in ("baseline","auxiliary") or not math.isfinite(auxiliary_weight) or auxiliary_weight<0:
        raise ValueError("registered arm and finite nonnegative auxiliary weight required")
    if logits.ndim != 4 or logits.shape[-1] != 4:
        raise ValueError("one candidate's frozen 4-output model required")
    if arm=="baseline" and auxiliary_weight!=0:
        raise ValueError("baseline must have auxiliary weight zero")
    seq=(1,2,3)
    scores=ctc_scores(logits,lengths,seq,blank=0)
    frames=lengths.to(device=logits.device,dtype=logits.dtype)
    # ctc_scores is negative NLL per target token; legacy primary uses NLL/frame.
    positive_nll=(-scores*len(seq))/frames
    # Compute legacy blank loss on the exact valid frames only, never padding.
    lp=F.log_softmax(logits,dim=-1)
    mask=(torch.arange(logits.shape[2],device=logits.device)[None,None,:] < lengths.to(logits.device)[:,:,None])
    blank_nll=-(lp[:,:,:,0].masked_fill(~mask,0).sum(-1))/frames
    margin_primary=blank_nll-positive_nll
    pos=positive_nll[:,0]+F.softplus(0.5-4.0*margin_primary[:,0])
    neg=0.35*blank_nll[:,1:]+F.softplus(0.5+4.0*margin_primary[:,1:])
    rows=torch.cat((pos[:,None],neg),dim=1)
    primary=(0.5*pos+0.5*neg.mean(dim=1)).mean()
    aux=margin_from_scores(scores,margin=margin,specificity_weight=specificity_weight)
    total=primary if auxiliary_weight==0 else primary+auxiliary_weight*aux.loss
    if not bool(torch.isfinite(total)):
        raise ValueError("nonfinite primary or combined loss")
    return LossReadback(primary,aux.loss,total,positive_nll,blank_nll,rows,aux)
