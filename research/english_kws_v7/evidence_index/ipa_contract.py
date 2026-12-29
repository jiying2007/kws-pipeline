"""Explicit deterministic IPA codepoint comparison, not a phoneme-PER claim."""
import unicodedata

def canonical_ipa(text,broad=False):
    if not isinstance(text,str):raise ValueError("IPA text")
    x=unicodedata.normalize('NFD',text).replace('ɡ','g').replace('ɚ','ə˞').replace('ɝ','ɜ˞')
    # Word boundaries and stress marks are reported separately, not identity.
    ignored=set('▁ ˈˌ\t\n')
    if broad:ignored.update('ːʰʲʷʼˠˤ̴̥̩̪̺̃̚')
    return ''.join(c for c in x if c not in ignored)

def target_ipa(path,ipa):
    a=[]
    for p in path:
        if p=='AH0':s='ə'
        elif p=='ER0':s='ə˞'
        else:s=ipa[p.rstrip('012')]
        a.append(s)
    return ''.join(a)

def edit(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        u=[i]
        for j,y in enumerate(b,1):u.append(min(d[j]+1,u[j-1]+1,d[j-1]+(x!=y)))
        d=u
    return d[-1]
