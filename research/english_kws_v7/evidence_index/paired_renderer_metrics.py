"""Exact paired renderer comparison using fixed matched word/config labels."""
from collections import defaultdict
def paired_renderer_metrics(rows, *, sources=('pink','vtl')):
    if len(sources)!=2 or len(set(sources))!=2:raise ValueError("exactly two distinct sources required")
    g=defaultdict(dict);seen=set()
    for q in rows:
        key=(q['word'],q['voice'])
        s=q['source'];n=q['refs'];e=q['errors'];ok=q['strict']
        if s not in sources or s in g[key] or q['sha'] in seen or type(n) is not int or n<1 or type(e) is not int or e<0 or type(ok) is not bool or ok!=(e==0):raise ValueError("invalid or duplicate row")
        seen.add(q['sha']);g[key][s]=q
    if any(set(a)!=set(sources) or a[sources[0]]['refs']!=a[sources[1]]['refs'] for a in g.values()):raise ValueError("unpaired or reference-length mismatch")
    a,b=sources
    return dict(pairs=len(g),both_exact=sum(x[a]['strict'] and x[b]['strict'] for x in g.values()),either_exact=sum(x[a]['strict'] or x[b]['strict'] for x in g.values()),a_lower_error=sum(x[a]['errors']<x[b]['errors'] for x in g.values()),b_lower_error=sum(x[b]['errors']<x[a]['errors'] for x in g.values()),tied_error=sum(x[a]['errors']==x[b]['errors'] for x in g.values()))
