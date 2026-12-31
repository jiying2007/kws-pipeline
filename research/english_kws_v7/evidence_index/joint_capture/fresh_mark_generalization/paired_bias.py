"""Retrospective paired score decomposition, no optimization or acceptance claim."""
from collections import defaultdict
import numpy as np

def pair_scores(v,b):
    v,b=float(v),float(b)
    if not np.isfinite([v,b]).all(): raise ValueError("nonfinite")
    return dict(delta=v-b,midpoint=(v+b)/2,complete=v>0 and b<0,
                correct_v=v>0,correct_b=b<0)
def summarize(pairs):
    if not pairs: raise ValueError("empty")
    a=np.array([[r['v'],r['b']] for r in pairs],dtype=float)
    d=a[:,0]-a[:,1];m=a.mean(axis=1)
    return dict(pairs=len(a),positive_delta=int(sum(d>0)),zero_delta=int(sum(d==0)),
                median_delta=float(np.median(d)),median_midpoint=float(np.median(m)),
                both_positive=int(sum((a[:,0]>0)&(a[:,1]>0))),
                both_negative=int(sum((a[:,0]<0)&(a[:,1]<0))),
                complete=int(sum((a[:,0]>0)&(a[:,1]<0))),
                reversed=int(sum((a[:,0]<0)&(a[:,1]>0))),
                median_B_vs_all=float(np.median([r['b_vs_all'] for r in pairs])),
                median_B_vs_sil=float(np.median([r['b_vs_sil'] for r in pairs])))
