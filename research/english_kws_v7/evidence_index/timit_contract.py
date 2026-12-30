"""Native TIMIT phone-token conventions and fixed optional exact CTC variants."""
import re,itertools
def phones(path):
    out=[]
    for p in path:
        p=p.upper();b=re.sub('[012]$','',p).lower()
        if p=='AH0':b='ax'
        elif b=='zh':b='z'  # published simplified model inventory
        out.append(b)
    return tuple(out)
CLOSURE={'b':'bcl','d':'dcl','g':'gcl','k':'kcl','p':'pcl','t':'tcl'}
def variants(path,vocab):
    """Canonical stress-aware phones; optional native stop closures and h# edges.
    No closure->release logit merge, no ax/ah collapse, no arbitrary phone aliases."""
    q=phones(path)
    if any(t not in vocab or t in ('[PAD]','[UNK]')for t in q):raise ValueError(q)
    choices=[((CLOSURE[t],t),(t,))if t in CLOSURE else ((t,),)for t in q]
    out=set()
    for seq in itertools.product(*choices):
        s=tuple(t for p in seq for t in p)
        for l,r in itertools.product(((),('h#',)),repeat=2):
            out.add(tuple(vocab[t]for t in (*l,*s,*r)))
    return sorted(out),len(q)
