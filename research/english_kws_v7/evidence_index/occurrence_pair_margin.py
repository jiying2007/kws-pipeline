"""Exact binary literal-event log-mass positive and pairwise/absolute margins."""
import numpy as np
from ctc_occurrence_loss import occurrence_loss

def pair_event_margin(positive_lp,negative_lp,query,relative_margin=2.,negative_cap=.001):
    if not np.isfinite(relative_margin) or relative_margin<0 or not 0<negative_cap<1:raise ValueError('invalid margins')
    a=occurrence_loss(positive_lp,[query],1.);b=occurrence_loss(negative_lp,[query],1.)
    if a is None or b is None:raise ValueError('unreachable event')
    la,ga,pa=a;lb,gb,pb=b
    # positive -log p; relative hinge log p_neg - log p_pos + margin;
    # negative cap hinge log p_neg - log cap. No score normalization or threshold fit.
    rel=max(0.,relative_margin+la-lb);absneg=max(0.,-lb-np.log(negative_cap))
    gp=ga.copy();gn=np.zeros_like(gb)
    if rel>0:gp+=ga;gn-=gb
    if absneg>0:gn-=gb
    return la+rel+absneg,gp,gn,dict(p_positive=pa,p_negative=pb,relative_active=rel>0,absolute_active=absneg>0)
