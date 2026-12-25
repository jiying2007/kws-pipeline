"""Aggregate matched independent observer ranks; never infer pronunciation truth.

A group contains the four candidate inputs in a two-by-two study. Comparisons
use rank within each observer's own vocabulary, not incomparable raw scores.
"""
from collections import defaultdict
from math import isfinite

def matched_quartets(left, right):
    """Require exact identity and roster; return row and all-four agreement."""
    def collect(rows):
        out={}
        for r in rows:
            i=r["id"];group=tuple(r["group"]);j=r["index"];scores=r["scores"]
            if i in out or not isinstance(j,int) or not 0<=j<4:
                raise ValueError("duplicate row or invalid reference")
            if scores is not None:
                if len(scores)!=4 or any(x is not None and not isfinite(x) for x in scores):
                    raise ValueError("invalid score vector")
                if not any(x is not None for x in scores):
                    scores=None
            if scores is None:win=None
            else:
                m=max(x for x in scores if x is not None)
                tied=[k for k,x in enumerate(scores) if x==m]
                win=tied[0] if len(tied)==1 else None
            out[i]=(group,j,win,scores is not None)
        return out
    a,b=collect(left),collect(right)
    if set(a)!=set(b) or not a:raise ValueError("unmatched or empty roster")
    groups=defaultdict(list);rows=[]
    for i in a:
        ga,j,wa,va=a[i];gb,k,wb,vb=b[i]
        if (ga,j)!=(gb,k):raise ValueError("unmatched group or reference")
        r=dict(id=i,group=ga,index=j,left=wa,right=wb,comparable=va and vb,
               both_correct=wa==j and wb==j,agree=wa is not None and wa==wb,
               both_wrong_same=wa is not None and wa==wb and wa!=j,
               left_only=wa==j and wb!=j,right_only=wb==j and wa!=j)
        groups[ga].append(r);rows.append(r)
    if any(sorted(x["index"] for x in z)!=[0,1,2,3] for z in groups.values()):
        raise ValueError("each group must have each of four indices exactly once")
    return dict(rows=len(rows),groups=len(groups),
        comparable=sum(r["comparable"] for r in rows),
        both_correct=sum(r["both_correct"] for r in rows),
        agree=sum(r["agree"] for r in rows),
        both_wrong_same=sum(r["both_wrong_same"] for r in rows),
        left_only=sum(r["left_only"] for r in rows),right_only=sum(r["right_only"] for r in rows),
        full4=sum(all(r["both_correct"] for r in z) for z in groups.values()),
        target_both=sum(r["both_correct"] for r in rows if r["index"]==0),
        details=rows)
