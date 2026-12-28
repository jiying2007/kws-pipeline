"""Complete-window energy validity, no future frames, conservative segment reset.
A rejected group contributes no phonetic evidence; do not bridge an invalid region.
Clip scores are diagnostic, not calibrated continuous-event FAR.
"""
import numpy as np
def runs(valid):
    v=np.asarray(valid)
    if v.ndim!=1 or v.dtype.kind!='b': raise ValueError('boolean clock')
    edge=np.flatnonzero(np.diff(np.r_[False,v,False]))
    return [(int(a),int(b)) for a,b in edge.reshape(-1,2)]
def blank_invalid(logp,valid):
    p=np.asarray(logp)
    v=np.asarray(valid)
    if p.ndim!=2 or p.shape[1]<2 or len(p)!=len(v) or not np.isfinite(p).all():raise ValueError('invalid emission')
    runs(v)
    out=p.copy()
    out[~v]=-100.
    out[~v,0]=0.
    return out
def segment_probability(runner,logp,valid,query):
    p=np.asarray(logp);v=np.asarray(valid)
    if p.ndim!=2 or len(p)!=len(v) or not np.isfinite(p).all():raise ValueError('invalid emission')
    return max((runner.probability(p[a:b],[query]) for a,b in runs(v)),default=0.)
def geometric(a,b):
    if not np.isfinite([a,b]).all() or not 0<=a<=1 or not 0<=b<=1:raise ValueError('invalid score')
    return float(np.sqrt(a*b))
