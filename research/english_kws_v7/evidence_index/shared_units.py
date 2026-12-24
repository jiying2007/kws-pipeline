"""Shared anonymous unit targets and leave-one-source retrieval preflight.

Caller supplies a TRAIN-only same-content parallel roster and a frozen codebook.
The screen is transductive if the codebook was learned on that roster; this
does not certify real pronunciation, a target wake word, or source admission.
"""
from __future__ import annotations
import numpy as np
from acoustic_units import assign,collapse,parallel_canonical,edit_ratio,ctc_feasible

def shared_targets_and_retrieval(features,centroids,input_lengths):
    """Return per-identity targets and strict source-conditional retrieval counts.

    features: dict[identity][renderer] -> [T,F], exactly the same renderer set
    for every identity. input_lengths: same nested keys, actual student frames.
    """
    if len(features)<2 or set(features)!=set(input_lengths):raise ValueError("bad roster")
    names=sorted(features);sources=sorted(features[names[0]])
    if len(sources)<3 or any(set(features[k])!=set(sources) or set(input_lengths[k])!=set(sources) for k in names):raise ValueError("incomplete parallel roster")
    raw={k:{s:collapse(assign(features[k][s],centroids)) for s in sources} for k in names}
    shared={}
    for text in names:
        mean,*_=parallel_canonical([features[text][s] for s in sources])
        shared[text]=collapse(assign(mean,centroids))
    feasible=sum(ctc_feasible(shared[k],input_lengths[k][s]) for k in names for s in sources)
    matches={};details=[]
    for source in sources:
        others=[s for s in sources if s!=source];can={}
        for k in names:
            mean,*_=parallel_canonical([features[k][s] for s in others])
            can[k]=collapse(assign(mean,centroids))
        counts={"n":len(names),"raw":0,"canonical":0}
        for j,k in enumerate(names):
            q=raw[k][source]
            a=np.array([np.mean([edit_ratio(q,raw[x][s]) for s in others]) for x in names])
            b=np.array([edit_ratio(q,can[x]) for x in names])
            ma=float(np.min(np.delete(a,j))-a[j]);mb=float(np.min(np.delete(b,j))-b[j])
            counts["raw"]+=int(ma>0);counts["canonical"]+=int(mb>0)
            details.append(dict(source=source,identity=k,raw_margin=ma,canonical_margin=mb,raw_hit=ma>0,canonical_hit=mb>0))
        matches[source]=counts
    return dict(targets=shared,matches=matches,feasible=feasible,unique=len({tuple(q) for q in shared.values()}),details=details)
