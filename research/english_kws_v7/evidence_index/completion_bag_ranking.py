"""Frozen equal-budget completion bag ranking. No threshold calibration."""
import numpy as np

def bag_max(score,indices):
    z=np.asarray(score,float);i=np.asarray(indices)
    if z.ndim!=1 or not np.isfinite(z).all() or i.ndim!=1 or len(i)==0 or not np.issubdtype(i.dtype,np.integer) or np.any(i<0) or np.any(i>=len(z)) or len(np.unique(i))!=len(i):raise ValueError('invalid score/indices')
    return float(z[i].max())

def compare_bags(positive,negative):
    a=np.asarray(positive,float);b=np.asarray(negative,float)
    if a.ndim!=1 or a.shape!=b.shape or not len(a)or not np.isfinite(a).all()or not np.isfinite(b).all():raise ValueError('invalid matched bags')
    return dict(n=len(a),rank_correct=int(sum(a>b)),ties=int(sum(a==b)),positive_above_blank=int(sum(a>0)),negative_above_blank=int(sum(b>0)),positive_median=float(np.median(a)),negative_median=float(np.median(b)),median_pair_margin=float(np.median(a-b)))
