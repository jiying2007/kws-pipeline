"""Fixed, separate broad-vowel hypothesis for research, not an accepted phone path."""
import numpy as np
from numpy_native_trainability import ctc_loss_gradient,logsoftmax

def grouped_path_score(logits,base_path,position,ids):
    """Equal-prior mean exact CTC mass over one explicit position's alternatives."""
    p=logsoftmax(np.asarray(logits,dtype=float));y=list(base_path);g=sorted(set(ids))
    if len(g)!=len(ids)or not g or min(g)<=0 or max(g)>=p.shape[1]or not -len(y)<=position<len(y):raise ValueError('invalid diagnostic alternatives')
    v=[]
    for i in g:
        z=y.copy();z[position]=i;v.append(-ctc_loss_gradient(p,z)[0])
    return float(np.logaddexp.reduce(v)-np.log(len(v)))

def paired_group_margin(logits,left,right,position,left_ids,right_ids):
    a,b=list(left),list(right);k=position%len(a)
    if len(a)!=len(b)or not -len(a)<=position<len(a)or a[:k]+a[k+1:]!=b[:k]+b[k+1:]or set(left_ids)&set(right_ids)or a[k]not in left_ids or b[k]not in right_ids:raise ValueError('not a disjoint single-position comparison')
    return grouped_path_score(logits,a,position,left_ids)-grouped_path_score(logits,b,position,right_ids)
