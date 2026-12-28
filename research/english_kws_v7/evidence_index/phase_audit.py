"""Fixed-budget block-phase and exact proposal-failure audit."""
import numpy as np
from proposal import block_proposals,emit_verified
def phased_proposals(d,phase,block=4):
    if not 0<=phase<block:raise ValueError('invalid phase')
    if phase==0:return block_proposals(d,block)
    # First partial block is confirmed at phase-1. Following full blocks
    # preserve the same maximum delay and cadence, no future.
    first=block_proposals(d[:phase],block)
    tail=[]
    for a in range(phase,len(d),block):
        end=min(len(d),a+block);v=d[a:end]
        if not np.isfinite(v).any():continue
        k,j,r=np.unravel_index(np.argmin(v),v.shape)
        if j>k+a:raise ValueError('unavailable')
        tail.append((int(k+a-j),int(k+a),int(r),int(end-1),float(v[k,j,r])))
    return first+tail
def legal_event(d,t,on,center,clip_end,role,tolerance=1280):
    t=np.asarray(t);d=np.asarray(d)
    st=t[:,None]-np.arange(d.shape[1])[None,:]*640-880
    mask=(t[:,None]>=center)&(t[:,None]<=center+2560)&(t[:,None]<clip_end)&(np.abs(st-on)<=tolerance)
    valid=mask&np.isfinite(d[:,:,role])
    rank=valid&(d[:,:,role]<d[:,:,1-role])
    return dict(legal=int(valid.sum()),rank=int(rank.sum()))
def strict_match(q,t,on,center,clip_end,tolerance=1280):
    a,k,r,c,d=q
    return center<=t[c]<=center+2560 and t[c]<clip_end and abs(t[a]-880-on)<=tolerance
def strict_stage(receipts,events,t,on,center,clip_end,role,cut):
    selected=[q for q in receipts if strict_match(q['proposal'],t,on,center,clip_end)]
    if not selected:return 'NO_SELECTED_STRICT'
    passed=[q for q in selected if min(q['teacher_distance'])<cut]
    if not passed:return 'TEACHER_REJECT'
    correct=[q for q in passed if int(np.argmin(q['teacher_distance']))==role]
    if not correct:return 'TEACHER_WRONG_ROLE'
    emitted=[e for e in events if e[2]==role and center<=t[e[3]]<=center+2560 and t[e[3]]<clip_end]
    if not emitted:return 'OVERLAP_SUPPRESSED'
    if strict_match(emitted[0],t,on,center,clip_end):return 'STRICT_EMIT'
    if any(strict_match(e,t,on,center,clip_end)for e in emitted):return 'EARLIER_LOOSE_MATCH'
    return 'OVERLAP_SUPPRESSED'
