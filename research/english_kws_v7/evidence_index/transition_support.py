"""Explicit context/sample-footprint and decision contract for local diagnostics.

Does not make role-dependent offline anchors causal or verify a phoneme.
The annotation interval is not the complete read footprint.
"""
from local_transition_features import transition_features
import numpy as np

def transition_footprint(sr,left,right,vowel_end):
    if type(sr)is not int or not 8000<=sr<=48000:raise ValueError('sample rate')
    if any(type(t)is not int for t in (left,right,vowel_end)) or not 0<=left<=right<vowel_end:raise ValueError('anchor')
    if right-left>round(.24*sr):return None
    n=round(.02*sr);mid=(left+right)//2
    ref=right+min((vowel_end-right)//2,round(.045*sr))
    if ref-n//2<right or ref-n//2+n>vowel_end:return None
    centers=[mid+round(t*sr/1000)for t in (-40,-20,0,20,40)]+[ref]
    frames=tuple((c-n//2,c-n//2+n)for c in centers)
    start=min(a for a,b in frames);end=max(b for a,b in frames)
    if start<0:return None
    # Current implementation validates whole supplied slice in addition
    # to frame calculations, so declare an envelope, not just its union.
    envelope=(min(start,left),max(end,vowel_end))
    return dict(frames=frames,frame_start=start,frame_end=end,read_start=envelope[0],read_end=envelope[1],earliest_decision_sample=envelope[1],annotated_interval=(left,vowel_end),uses_outside_annotation=start<left or end>vowel_end)

def bounded_transition_features(pcm,sr,left,right,vowel_end,*,context_start,context_end,available_until):
    x=np.asarray(pcm)
    if x.ndim!=1 or any(type(i)is not int for i in (context_start,context_end,available_until)):
        raise ValueError('mono PCM and integer bounds')
    if not 0<=context_start<context_end<=len(x) or not 0<=available_until<=len(x) or vowel_end>len(x):
        raise ValueError('context/prefix')
    f=transition_footprint(sr,left,right,vowel_end)
    if f is None:return None
    lo,hi=f['read_start'],f['read_end']
    if not context_start<=lo<=hi<=context_end or available_until<f['earliest_decision_sample']:
        return None
    # Only the explicitly authorized and available sample envelope is read.
    # Translation by integer samples preserves all frame centers exactly.
    return transition_features(x[lo:hi],sr,left-lo,right-lo,vowel_end-lo)
