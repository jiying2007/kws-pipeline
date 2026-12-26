"""Exact disjoint CTC edit-role mass and a common-clock contrastive objective.
Closed role odds are not open-set confidence; unenumerated mass is explicit.
"""
import numpy as np
from ctc_sequence_risk import _validate, batched_log_mass
from temporal_relation import marginal_ctc

def _roles(p,roles):
    p=_validate(p)
    if len(roles)<2:raise ValueError('need competing roles')
    seen=set();out=[]
    for role in roles:
        y=[tuple(a) for a in role]
        if not y or len(y)!=len(set(y)) or seen.intersection(y):raise ValueError('overlapping or empty role')
        if any(any(not isinstance(k,(int,np.integer)) or not 0<k<p.shape[1] for k in a) for a in y):raise ValueError('invalid phone')
        seen.update(y);out.append(y)
    return p,out

def edit_role_mass(p,roles):
    p,roles=_roles(p,roles);mass=[]
    for r in roles:
        a=[]
        for n in sorted({len(y) for y in r}):
            a.extend(batched_log_mass(p,[y for y in r if len(y)==n]))
        mass.append(np.logaddexp.reduce(a))
    mass=np.array(mass);total=float(np.logaddexp.reduce(mass))
    if total>1e-7:raise ValueError('role union exceeds probability one')
    return dict(log_mass=mass,log_mean_mass=mass-np.log([len(r) for r in roles]),union=float(np.exp(total)),outside=float(-np.expm1(min(0.,total))))

def edit_role_loss(p,roles,correct):
    """Normalized joint contrast over disjoint explicit edit roles.
    Returns analytic logits gradient. Its output is not wake probability.
    """
    p,roles=_roles(p,roles)
    if not isinstance(correct,(int,np.integer)) or not 0<=correct<len(roles):raise ValueError('bad role')
    n=max(len(y) for r in roles for y in r)
    if n<1:raise ValueError('no nonempty role')
    vals=[];gr=[]
    for r in roles:
        if not all(y for y in r):raise ValueError('empty label not supported for training')
        v,g=marginal_ctc(p,r,reference_length=n);vals.append(v);gr.append(g)
    vals=np.array(vals);z=-vals;norm=np.logaddexp.reduce(z);w=np.exp(z-norm)
    return float(norm-z[correct]),gr[correct]-sum(float(x)*g for x,g in zip(w,gr))
