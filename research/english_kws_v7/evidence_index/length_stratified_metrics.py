"""Aggregate complete-sequence and edit results by reference length and voice pair.
No model selection or thresholds; caller supplies fixed reference labels/results.
"""
from collections import defaultdict
def length_metrics(rows):
    groups=defaultdict(list)
    seen=set()
    for q in rows:
        n=q['refs'];e=q['errors'];s=q['strict'];sha=q['sha']
        if type(n) is not int or n<1 or type(e) is not int or e<0 or type(s) is not bool or s!=(e==0) or sha in seen:
            raise ValueError("invalid or duplicate row")
        seen.add(sha);groups[n].append(q)
    return {str(n):dict(rows=len(a),refs=n*len(a),errors=sum(q['errors'] for q in a),strict=sum(q['strict'] for q in a)) for n,a in sorted(groups.items())}

def paired_voice_metrics(rows, *, voices=('F','M')):
    groups=defaultdict(dict)
    if len(voices)!=2 or len(set(voices))!=2:raise ValueError("two distinct voices required")
    for q in rows:
        key=q['word'];voice=q['voice']
        if voice not in voices or voice in groups[key] or type(q['strict']) is not bool:raise ValueError("duplicate, unexpected voice or invalid strict")
        groups[key][voice]=q['strict']
    if any(set(a)!=set(voices) for a in groups.values()):raise ValueError("unpaired word")
    return dict(words=len(groups),both_exact=sum(all(a.values()) for a in groups.values()),either_exact=sum(any(a.values()) for a in groups.values()))
