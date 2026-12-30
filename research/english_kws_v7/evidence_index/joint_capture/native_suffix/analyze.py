"""Aggregate paired intervention deltas without hiding individual false tails."""
import numpy as np

def analyze(rows):
    if not rows:
        raise ValueError("empty intervention panel")
    out={}
    for site in rows[0]['sites']:
        out[site]={}
        for arm,view in (('critical_repair',1),('control_repair',1),('word_repair',1),('critical_damage',0),('control_damage',0),('word_damage',0)):
            delta=np.asarray([np.asarray(r['sites'][site]['scores'][arm])-np.asarray(r['base'][view]) for r in rows],dtype=float)
            if delta.ndim!=2 or delta.shape[1]!=3 or not np.isfinite(delta).all():
                raise ValueError("expected finite true/near/unrelated path scores")
            margin=delta[:,0]-np.maximum(delta[:,1],delta[:,2])
            out[site][arm]=dict(mean_delta=delta.mean(0).tolist(),median_delta=np.median(delta,axis=0).tolist(),
             max_delta=delta.max(0).tolist(),median_conservative_margin_delta=float(np.median(margin)),
             true_improved=int((delta[:,0]>0).sum()),true_gain_at_least_half=int((delta[:,0]>=.5).sum()),
             true_gain_and_both_negative_nonrise=int(((delta[:,0]>=.5)&(delta[:,1]<=0)&(delta[:,2]<=0)).sum()),
             per_source=[dict(i=r['i'],delta=d.tolist()) for r,d in zip(rows,delta)])
    return out
