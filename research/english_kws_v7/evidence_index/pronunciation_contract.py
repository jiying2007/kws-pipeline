"""Do not erase unsupported pronunciation variants before deciding ambiguity."""
import re
from collections import defaultdict

def variants_from_cmudict(lines):
    words=defaultdict(set)
    for line in lines:
        s=line.split('#',1)[0].strip()
        if not s or s.startswith(';;;'):continue
        f=s.split()
        if len(f)<2:raise ValueError("empty pronunciation")
        w=re.sub(r'\(\d+\)$','',f[0]).lower()
        seq=tuple(f[1:])
        if not w or any(not re.fullmatch('[A-Z]+[012]?',p) for p in seq):raise ValueError("invalid pronunciation")
        words[w].add(seq)
    return dict(words)

def judge(word,observed,variants,vocab):
    stress=variants.get(word.lower(),set());full={tuple(re.sub('[012]$','',p) for p in a) for a in stress}
    observed=tuple(observed)
    supported={a for a in full if all(p in vocab for p in a)}
    if not full:state='MISSING'
    elif len(full)!=1:state='AMBIGUOUS'
    elif not supported:state='UNSUPPORTED'
    elif observed not in full:state='REFERENCE_MISMATCH'
    else:state='UNIQUE_SUPPORTED'
    return dict(state=state,full_variants=len(full),supported_variants=len(supported),stress_variants=len(stress),observed_in_full=observed in full,observed_supported=observed in supported)
