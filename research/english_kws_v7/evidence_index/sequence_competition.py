"""Same-input full-path competition. Distinct literal paths only.
Log masses are unnormalised exact CTC path masses, not arbitrary aligner scores.
An omitted body can be contained in a complete phrase: only full-sequence
competition may use it as a foil; occurrence negatives must exclude subpaths.
"""
import numpy as np
def competition_paths(paths,role):
    p=tuple(tuple(x)for x in paths)
    if len(p)!=4 or len(set(p))!=4 or role not in range(4) or any(not x or any(type(k)!=int or k<=0 for k in x)for x in p):
        raise ValueError('invalid path roles')
    if len(p[0])<=len(p[2]) or len(p[1])<=len(p[3]) or p[0][-len(p[2]):]!=p[2] or p[1][-len(p[3]):]!=p[3] or p[0][:-len(p[2])]!=p[1][:-len(p[3])]:
        raise ValueError('missing-prefix roles')
    full=(p[1-role],) if role<2 else p[:2]
    # full sequence alternate also includes missing-prefix body for present phrase
    exact=full+(p[role+2],) if role<2 else full
    for q in full:
        if any(p[role][i:i+len(q)]==q for i in range(len(p[role])-len(q)+1)):raise ValueError('foil occurs in truth')
    return p[role],exact,full
def contrast_nll(log_true,log_foils,margin=1.):
    a=np.asarray(log_foils,dtype=float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or not np.isfinite([log_true,margin]).all() or margin<0:raise ValueError('invalid log masses')
    z=np.r_[0.,a-float(log_true)+margin];q=np.exp(z-z.max());pr=q/q.sum()
    loss=float(z.max()+np.log(q.sum()))
    return loss,float(-pr[1:].sum()),pr[1:]
