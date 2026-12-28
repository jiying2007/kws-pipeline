"""Word/voice pair coverage contract for synthetic development experiments."""
from collections import Counter,defaultdict
import re

def voice_pairs(rows,voices=('F','M')):
    if len(voices)!=2 or len(set(voices))!=2:raise ValueError("expected two distinct configurations")
    g=defaultdict(dict);seen=set()
    for q in rows:
        w=q['word'];lab=tuple(q['lab']);s=q['sha'];v=q['voice']
        if not isinstance(w,str) or not w or not lab or v not in voices or v in g[(w,lab)] or not re.fullmatch('[0-9a-f]{64}',s) or s in seen:raise ValueError("invalid paired row")
        g[(w,lab)][v]=q;seen.add(s)
    if not g or any(set(a)!=set(voices) for a in g.values()):raise ValueError("incomplete voice pair")
    return [(a[voices[0]],a[voices[1]]) for a in g.values()]

def match_pair_controls(new_pairs,old_pairs):
    pool=defaultdict(list)
    for a in old_pairs:
        if len(a)!=2 or a[0]['lab']!=a[1]['lab'] or a[0]['word']!=a[1]['word']:raise ValueError("invalid control pair")
        pool[(len(a[0]['lab']),tuple(q['voice'] for q in a))].append(a)
    used=Counter();out=[]
    for a in new_pairs:
        if len(a)!=2 or a[0]['lab']!=a[1]['lab'] or a[0]['word']!=a[1]['word']:raise ValueError("invalid new pair")
        c=pool[len(a[0]['lab']),tuple(q['voice'] for q in a)]
        c=[b for b in c if b[0]['word']!=a[0]['word'] and not ({q['sha'] for q in a}&{q['sha'] for q in b})]
        if not c:raise ValueError("no matching source/config/label length control")
        b=min(c,key=lambda p:(used[p[0]['word']],abs(sum(q['frames'] for q in p)-sum(q['frames'] for q in a)),p[0]['sha']))
        used[b[0]['word']]+=1;out.append(b)
    if not out:raise ValueError("empty new pair roster")
    return out
