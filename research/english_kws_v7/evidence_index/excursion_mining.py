"""Dev-only equal-quota false excursion mining, not a decision threshold."""
import numpy as np

def excursions(indices,positive):
    """Maximal contiguous positive runs on the original clock; gaps split runs."""
    t=np.asarray(indices,dtype=int);b=np.asarray(positive,dtype=bool)
    if t.ndim!=1 or b.shape!=t.shape or np.any(np.diff(t)<=0):raise ValueError('invalid original clock')
    runs=[];cur=[]
    for j,on in enumerate(b):
        if on:
            if cur and t[j]!=t[cur[-1]]+1:runs.append(cur);cur=[]
            cur.append(j)
        elif cur:runs.append(cur);cur=[]
    if cur:runs.append(cur)
    return runs

def select_excursion_first(indices,scores,positive,quota):
    """Take highest-scoring member of each disjoint false excursion, then fill exactly.
    A leftover greedy max-distance rule spreads sample support; tie by score, then earlier tick.
    No use of evaluation traces, labels or threshold retuning.
    """
    t=np.asarray(indices,dtype=int);v=np.asarray(scores,dtype=float);b=np.asarray(positive,dtype=bool)
    if t.ndim!=1 or v.shape!=t.shape or b.shape!=t.shape or not np.isfinite(v).all()or not 0<=quota<=len(t):raise ValueError('invalid selection')
    if quota==0:return np.empty(0,dtype=int)
    groups=excursions(t,b);first=[max(g,key=lambda j:(v[j],-t[j]))for g in groups];first=sorted(first,key=lambda j:(-v[j],t[j]));chosen=first[:quota];remain=set(range(len(t)))-set(chosen)
    while len(chosen)<quota:
        # Maintain high-error coverage with diversity. Use at most one nonpositive fallback only if all positives exhausted.
        j=max(remain,key=lambda j:(int(b[j]),min((abs(t[j]-t[k])for k in chosen),default=len(t)),v[j],-t[j]));chosen.append(j);remain.remove(j)
    return np.array(sorted(chosen),dtype=int)
