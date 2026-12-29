"""Development-only recipe selection across explicitly independent synth roots.
Caller freezes recipe before evaluation; diagnostic splice cannot be selected.
"""
from itertools import product
def summarize(recipe,families,roles):
    roots=tuple(families)
    if not roots or set(recipe)!=set(roots)or set(roles)!=set(roots):raise ValueError('inconsistent roots')
    ff=[families[s][recipe[s]]for s in roots];rr=[roles[s][recipe[s]]for s in roots]
    if not ff[0]or not rr[0]or any(set(x)!=set(ff[0])for x in ff)or any(set(x)!=set(rr[0])for x in rr):raise ValueError('inconsistent matched identities')
    if any(type(v)is not bool for x in ff+rr for v in x.values()):raise ValueError('explicit boolean qualification required')
    a={g:sum(x[g]for x in ff)for g in ff[0]};b={g:sum(x[g]for x in rr)for g in rr[0]}
    return dict(families2=sum(v>=2 for v in a.values()),families3=sum(v==3 for v in a.values()),root_families=sum(a.values()),roles2=sum(v>=2 for v in b.values()),per_family=a,per_role=b)
def select_development(families,roles,allowed=('natural','boundary')):
    if tuple(allowed)!=('natural','boundary'):raise ValueError('only fixed natural recipe arms eligible')
    roots=tuple(families)
    if len(roots)!=3:raise ValueError('exactly three independent roots required for this policy')
    candidates=[]
    for a in product(allowed,repeat=len(roots)):
        recipe=dict(zip(roots,a));candidates.append(dict(recipe=recipe,**summarize(recipe,families,roles)))
    return max(candidates,key=lambda x:(x['families2'],x['families3'],x['root_families'],x['roles2'],-sum(v=='boundary'for v in x['recipe'].values())))
