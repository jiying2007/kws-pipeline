"""Research-only crossed-quartet auxiliary objective. NOT a dataset admission gate.

Callers must supply independently admitted, source-qualified examples. This
module does not read audio, labels or model files, modify the runtime, or enable
any trainer. A quartet is [Hey+target, Say+target, Hey+near, Say+near].
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Sequence
import torch
import torch.nn.functional as F

ROLES = ("HT", "ST", "HN", "SN")

@dataclass(frozen=True)
class Member:
    row_id: str
    pcm_sha256: str
    source_component: str
    match_group: str
    augmentation_receipt: str
    split: str
    role: str
    detector: str

def _digest(s: str) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)

def validate_quartets(quartets: Sequence[Sequence[Member]], *,
                      admitted: dict[str, Member], detector: str,
                      split: str) -> None:
    """Validate correspondence against a caller-verified, immutable roster.

    Admission and lineage authentication belong to the dataset verifier. The
    supplied roster must already be verified independently; this function
    cannot turn self-attested metadata or synthetic intended labels into truth.
    """
    if not quartets or detector not in ("MERO", "VOSEN") or split not in ("TRAIN", "DEV"):
        raise ValueError("non-empty registered TRAIN/DEV quartets and one detector required")
    seen_rows = set()
    seen_pcm = set()
    for q in quartets:
        if len(q) != 4 or tuple(m.role for m in q) != ROLES:
            raise ValueError("quartet must have ordered HT, ST, HN, SN members")
        match = {(m.source_component,m.match_group,m.augmentation_receipt) for m in q}
        if len(match) != 1 or any(not m.source_component or not m.match_group or not _digest(m.augmentation_receipt) for m in q):
            raise ValueError("quartet must share verified source, match group and augmentation receipt")
        for m in q:
            if (not m.row_id or not _digest(m.pcm_sha256) or m.detector != detector or m.split != split
                or admitted.get(m.row_id) != m):
                raise ValueError("unregistered, wrong split/detector, or mismatched member")
            if m.row_id in seen_rows or m.pcm_sha256 in seen_pcm:
                raise ValueError("repeated row or PCM")
            seen_rows.add(m.row_id)
            seen_pcm.add(m.pcm_sha256)

def _target(sequence: Sequence[int], vocab: int, blank: int) -> tuple[int,...]:
    if isinstance(blank, bool) or not isinstance(blank, int) or not 0 <= blank < vocab:
        raise ValueError("invalid blank")
    seq=tuple(sequence)
    if not seq or any(isinstance(x,bool) or not isinstance(x,int) or not 0<=x<vocab or x==blank for x in seq):
        raise ValueError("empty target, blank or invalid token")
    return seq

def minimum_ctc_frames(sequence: Sequence[int]) -> int:
    """Repeated adjacent labels require a real blank frame in between."""
    if not sequence:
        raise ValueError("empty sequence")
    return len(sequence) + sum(a==b for a,b in zip(sequence,sequence[1:]))

def ctc_scores(logits: torch.Tensor, lengths: torch.Tensor,
               sequence: Sequence[int], *, blank: int=0) -> torch.Tensor:
    """One fixed target's finite raw log mass, normalized by its token count.

    logits shape [Q,4,T,V]; matched registered windows must have equal lengths
    within each quartet, and lengths mask out only padding after that window.
    Input values are *logits*, not probabilities or reused primary CTC NLL.
    """
    if logits.ndim!=4 or logits.shape[1]!=4 or logits.shape[0]==0 or logits.shape[2]==0 or logits.shape[3]<2:
        raise ValueError("logits must be nonempty [Q,4,T,V]")
    if logits.dtype not in (torch.float32, torch.float64):
        raise ValueError("use fp32/fp64 logits for stable CTC")
    q,_,t,v=logits.shape
    if lengths.shape!=(q,4) or lengths.dtype not in (torch.int32,torch.int64):
        raise ValueError("lengths must be integer [Q,4]")
    ll=lengths.detach().cpu().to(torch.long)
    seq=_target(sequence,v,blank)
    required=minimum_ctc_frames(seq)
    if bool((ll<required).any()) or bool((ll>t).any()):
        raise ValueError("CTC alignment impossible or input length outside tensor")
    if not bool((ll==ll[:, :1]).all()):
        raise ValueError("matched members require equal registered window length")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("nonfinite logits")
    flat=logits.reshape(q*4,t,v)
    lp=F.log_softmax(flat,dim=-1).transpose(0,1).contiguous()
    if not bool(torch.isfinite(lp).all()):
        raise ValueError("nonfinite CTC log probabilities; no score or gradient admitted")
    # Each input evaluates the SAME detector target. Do not pass the spoken
    # transcript for negatives, or mask impossible alignments as loss zero.
    targets=torch.tensor(seq,dtype=torch.long,device=logits.device).repeat(q*4)
    target_lengths=torch.full((q*4,),len(seq),dtype=torch.long)
    nll=F.ctc_loss(lp,targets,ll.reshape(-1),target_lengths,blank=blank,
                   reduction="none",zero_infinity=False)
    if not bool(torch.isfinite(nll).all()):
        raise ValueError("nonfinite raw CTC loss; no score or gradient admitted")
    return -nll.reshape(q,4)/len(seq)

@dataclass(frozen=True)
class QuartetLoss:
    scores: torch.Tensor
    prefix_margin: torch.Tensor
    tail_margin: torch.Tensor
    specificity_margin: torch.Tensor
    interaction: torch.Tensor
    prefix_hinge: torch.Tensor
    tail_hinge: torch.Tensor
    specificity_hinge: torch.Tensor
    loss: torch.Tensor
    both_single_swap_pass: torch.Tensor
    specificity_pass: torch.Tensor
    all_three_pass: torch.Tensor

def margin_from_scores(scores: torch.Tensor, *, margin: float, specificity_weight: float=1.0) -> QuartetLoss:
    """Hinge each contrast before any average; interaction diagnostic only.

    No implicit deployment threshold: caller must pre-register a finite positive
    research margin and specificity weight. SN is an additional independent
    specificity control, not a substitute for either single-swap contrast.
    """
    if scores.ndim!=2 or scores.shape[0]==0 or scores.shape[1]!=4 or not torch.is_floating_point(scores) or not bool(torch.isfinite(scores).all()):
        raise ValueError("finite floating [Q,4] scores required")
    if not math.isfinite(margin) or margin<=0 or not math.isfinite(specificity_weight) or specificity_weight<0:
        raise ValueError("positive margin and finite nonnegative specificity weight required")
    ht,st,hn,sn=scores.unbind(1)
    prefix,tail,spec=ht-st,ht-hn,ht-sn
    inter=ht-st-hn+sn
    hp,htail,hs=F.relu(margin-prefix),F.relu(margin-tail),F.relu(margin-spec)
    loss=(hp+htail+specificity_weight*hs).mean()/(2.0+specificity_weight)
    both=(prefix>=margin)&(tail>=margin)
    specific=spec>=margin
    return QuartetLoss(scores,prefix,tail,spec,inter,hp,htail,hs,loss,both,specific,both&specific)

def quartet_loss(logits: torch.Tensor, lengths: torch.Tensor, sequence: Sequence[int], *,
                 margin: float, blank: int=0, specificity_weight: float=1.0) -> QuartetLoss:
    return margin_from_scores(ctc_scores(logits,lengths,sequence,blank=blank),
                              margin=margin,specificity_weight=specificity_weight)
