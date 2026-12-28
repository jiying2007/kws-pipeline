"""Pair-stratified complete-family coverage, independent of recipe selection."""
from itertools import combinations
from collections import Counter

def pair_summary(by_root, strata):
    if len(by_root)<2 or not strata: raise ValueError("need multiple roots and strata")
    for root,rows in by_root.items():
        if set(rows)!=set(strata): raise ValueError("different attempted families")
        for v in rows.values():
            if set(v)!={0,1} or any(type(x) is not bool for x in v.values()): raise ValueError("boolean, both roles")
    out={}
    for n in (2,3):
        for roots in combinations(sorted(by_root),n):
            cells={}
            for s in sorted(set(strata.values())):
                ids=[g for g in strata if strata[g]==s]
                roles=[sum(all(by_root[r][g][i] for r in roots) for i in (0,1)) for g in ids]
                cells[s]={"attempted_families":len(ids),"complete_families":sum(v==2 for v in roles),"shared_roles":sum(roles)}
            out["|".join(roots)]=cells
    return out
