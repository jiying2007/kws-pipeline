"""Fail-closed validation of weak-labelled external synthetic development partitions."""
import re
from collections import Counter

def partition_summary(rows, *, speaker_disjoint=True, family_prefix=4):
    if type(speaker_disjoint)!=bool or type(family_prefix)!=int or family_prefix<1:raise ValueError("invalid flags")
    groups={}
    for role in ('train','held'):groups[role]={'sha':set(),'word':set(),'family':set(),'label':set(),'speaker':set(),'lengths':Counter(),'rows':0}
    seen=set()
    for q in rows:
        role=q['role'];w=q['word'];lab=tuple(q['lab']);sha=q['sha'];sp=q['voice']
        if role not in groups or not isinstance(w,str) or not re.fullmatch('[a-z]+',w) or not lab or any(not isinstance(x,str) or not x for x in lab) or not isinstance(sha,str) or not re.fullmatch('[0-9a-f]{64}',sha) or sha in seen or not isinstance(sp,str) or not sp:raise ValueError("invalid/duplicate row")
        seen.add(sha);g=groups[role];g['sha'].add(sha);g['word'].add(w);g['family'].add(w[:family_prefix]);g['label'].add(lab);g['speaker'].add(sp);g['lengths'][len(lab)]+=1;g['rows']+=1
    a,b=groups['train'],groups['held']
    if not a['rows'] or not b['rows']:raise ValueError("empty role")
    for k in ('sha','word','family','label')+ (('speaker',) if speaker_disjoint else ()):
        if a[k]&b[k]:raise ValueError("train/held overlap: "+k)
    return {k:dict(rows=v['rows'],words=len(v['word']),families=len(v['family']),speakers=len(v['speaker']),lengths=dict(v['lengths'])) for k,v in groups.items()}

def length_slot_counts(batches):
    c=Counter()
    for b in batches:
        if not b:raise ValueError("empty batch")
        for lab in b:
            if not lab or any(not isinstance(p,str) or not p for p in lab):raise ValueError("invalid labels")
            c[len(lab)]+=1
    if not c:raise ValueError("empty schedule")
    return dict(c)

def balanced_source_slots(pools, lengths, steps, sources):
    """Alternate sources per position and step, use separate source/length cursors.

    Pools contain ID lists by source then reference length. Require complete
    coverage of the selected pools; never silently drop periodic identities.
    """
    if len(sources)!=2 or len(set(sources))!=2 or set(pools)!=set(sources) or type(steps)!=int or steps<1 or not lengths or len(lengths)%2:raise ValueError("invalid source schedule")
    seen=set();used=set();cursor=Counter();out=[]
    for s in sources:
        if set(pools[s])!=set(lengths):raise ValueError("invalid length pools")
        for n,ids in pools[s].items():
            if not ids or len(set(ids))!=len(ids) or any(not isinstance(i,str) or not i or i in seen for i in ids):raise ValueError("empty / duplicate pool")
            seen.update(ids)
    for step in range(steps):
        b=[]
        for j,n in enumerate(lengths):
            s=sources[(step+j)%2];a=pools[s][n];i=a[cursor[s,n]%len(a)];cursor[s,n]+=1;b.append(i);used.add(i)
        out.append(b)
    if used!=seen:raise ValueError("incomplete identity coverage")
    return out
