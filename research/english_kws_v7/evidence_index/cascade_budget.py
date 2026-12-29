"""Calibrate a deterministic maximum-score threshold under a call budget."""
import numpy as np
def threshold_for_budget(scores,fraction):
    a=np.asarray(scores,dtype=float)
    if a.ndim!=1 or len(a)==0 or not np.isfinite(a).all()or not 0<=fraction<=1:raise ValueError("invalid budget")
    n=int(np.floor(len(a)*fraction))
    if n==0:return float(np.nextafter(a.max(),np.inf))
    if n==len(a):return float(a.min())
    # A tie cannot exceed the registered budget.
    return float(np.nextafter(np.sort(a)[::-1][n],np.inf))
def causal_subsequence_score(lp,tokens):
    """Viterbi-like ordered token peak score, no probability or CTC claim."""
    p=np.asarray(lp,dtype=float);q=np.asarray(tokens,dtype=int)
    if p.ndim!=2 or q.ndim!=1 or not len(q)or np.any(q<=0)or np.any(q>=p.shape[1])or not np.isfinite(p).all():raise ValueError("invalid input")
    if len(p)<len(q):return -1e9
    dp=np.maximum.accumulate(p[:,q[0]])
    for k in q[1:]:
        dp=np.maximum.accumulate(np.r_[-np.inf,dp[:-1]]+p[:,k])
    return float(dp[-1]/len(q))

# Causal per-tick budget extension; legacy API preserved.
"""Causal candidate-triggered same-window verifier budget, integer sample clock."""
import math
class SampleBudget:
    def __init__(self,rate_num,rate_den=1,burst=1,sample_rate=16000):
        if any(type(x) is not int or x<=0 for x in (rate_num,rate_den,burst,sample_rate)):
            raise ValueError('positive integer budget required')
        self.rate=rate_num;self.unit=rate_den*sample_rate;self.capacity=burst*self.unit
        self.credit=self.capacity;self.clock=0;self.calls=0
    def tick(self,stamp,want):
        if type(stamp) is not int or stamp<=self.clock or type(want) is not bool:
            raise ValueError('strict sample clock and boolean gate required')
        self.credit=min(self.capacity,self.credit+(stamp-self.clock)*self.rate);self.clock=stamp
        if want and self.credit>=self.unit:
            self.credit-=self.unit;self.calls+=1;return True
        return False
def wanted(scores,threshold):
    if not math.isfinite(threshold) or threshold<0 or not len(scores):
        raise ValueError('invalid gate')
    vals=list(scores)
    if any(not math.isfinite(x)or x<0 for x in vals):raise ValueError('invalid scores')
    return bool(max(vals)>0 and max(vals)>=threshold)
def service_queue(stamps,service_ms,sample_rate=16000):
    """Compute serial completion time from observed host service durations;
    includes delay from earlier work, not hardware or end-to-end latency."""
    if len(stamps)!=len(service_ms)or any(not math.isfinite(v)or v<0 for v in service_ms)or any(type(x)is not int or x<0 for x in stamps)or any(a>=b for a,b in zip(stamps,stamps[1:])):
        raise ValueError('invalid service trace')
    end=0.;out=[]
    for stamp,ms in zip(stamps,service_ms):
        t=stamp*1000/sample_rate;end=max(t,end)+ms;out.append(end-t)
    return out

class RisingGate:
    """Per-query causal rise gate; a new flow clears score history, not budget."""
    def __init__(self,floor,ratio,epsilon=1e-15):
        if not all(math.isfinite(x)for x in (floor,ratio,epsilon))or floor<0 or ratio<1 or epsilon<=0:
            raise ValueError('invalid rising gate')
        self.floor=floor;self.ratio=ratio;self.epsilon=epsilon;self.previous=None;self.flow=None
    def step(self,flow,scores):
        vals=list(scores)
        if not vals or any(not math.isfinite(x)or x<0 for x in vals):
            raise ValueError('invalid score row')
        prev=self.previous if flow==self.flow and self.previous is not None else [0.]*len(vals)
        if len(prev)!=len(vals):raise ValueError('query dimensions changed')
        hit=tuple(bool(v>0 and v>=self.floor and v>self.ratio*max(u,self.epsilon))for v,u in zip(vals,prev))
        self.previous=vals;self.flow=flow
        return hit
