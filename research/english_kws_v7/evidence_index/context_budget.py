"""Deterministic label-only budgeted context coverage; no held/test information."""
from collections import Counter
import hashlib

def contexts(lab):
    p=tuple(lab)
    if not p or any(not isinstance(x,str) or not x or x in ('^','$') for x in p): raise ValueError("invalid labels")
    p=('^',)+p+('$',)
    return {(k,p[i:i+k]) for k in (2,3) for i in range(len(p)-k+1)}

def weighted_new_score(lab,counts):
    # Weighted diminishing returns; context counts are type occurrences across unique words.
    return sum((2 if k==2 else 1)/(1+counts.get((k,t),0)) for k,t in sorted(contexts(lab)))

def select_budget(rows,initial,quota,seed,mode):
    if mode not in ('hash','coverage') or not isinstance(seed,str) or not isinstance(quota,dict) or any(type(k)!=int or type(v)!=int or min(k,v)<1 for k,v in quota.items()): raise ValueError("invalid policy")
    data=list(rows); ids=[q['id'] for q in data]
    if len(set(ids))!=len(ids) or any(not isinstance(x,str) or not x for x in ids): raise ValueError("duplicate/invalid IDs")
    for q in data: contexts(q['lab'])
    cnt=Counter()
    for lab in initial:cnt.update(contexts(lab))
    before=set(cnt); chosen=[]; seq=set(); families=set()
    def rank(q): return hashlib.sha256((seed+':'+q['id']).encode()).hexdigest()
    for n,num in sorted(quota.items()):
        for _ in range(num):
            avail=[q for q in data if len(q['lab'])==n and q['id'] not in chosen and tuple(q['lab']) not in seq and q['family'] not in families]
            if not avail: raise ValueError("insufficient quota")
            q=min(avail,key=lambda q:(-weighted_new_score(q['lab'],cnt) if mode=='coverage' else 0,rank(q),q['id']))
            chosen.append(q['id']);seq.add(tuple(q['lab']));families.add(q['family']);cnt.update(contexts(q['lab']))
    return chosen, {str(k):sum(t[0]==k for t in set(cnt)-before) for k in (2,3)}

def paired_word_delta(before,after,sources=('pink','vtl')):
    """Descriptive paired error change, fixed identical two-source word roster."""
    def index(rows):
        out={}
        for q in rows:
            key=(q['word'],q['voice'],q['source'])
            e=q['errors'];r=q['refs']
            if key in out or q['source'] not in sources or type(e)!=int or e<0 or type(r)!=int or r<1 or type(q['strict'])!=bool or q['strict']!=(e==0):raise ValueError("invalid row")
            out[key]=q
        if not out:raise ValueError("empty roster")
        return out
    if len(sources)!=2 or len(set(sources))!=2:raise ValueError("invalid sources")
    a,b=index(before),index(after)
    if set(a)!=set(b):raise ValueError("roster mismatch")
    words={k[:2] for k in a}
    delta=[]
    for w in sorted(words):
        ks=[w+(s,) for s in sources]
        if any(k not in a or a[k]['sha']!=b[k]['sha'] or a[k]['refs']!=b[k]['refs'] for k in ks):raise ValueError("identity mismatch")
        delta.append(sum(b[k]['errors']-a[k]['errors'] for k in ks))
    return dict(words=len(words),wins=sum(d<0 for d in delta),losses=sum(d>0 for d in delta),ties=sum(d==0 for d in delta),error_delta=sum(delta))
