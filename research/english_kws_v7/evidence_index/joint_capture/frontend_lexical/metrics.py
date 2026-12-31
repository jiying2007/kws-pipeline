"""Fixed word normalization and position-based body readout; no contains-word credit."""
import re
def words(s):return re.findall(r"[a-z]+(?:'[a-z]+)?",s.lower())
def evidence(pred,expected,foil):
 p,e,f=map(words,(pred,expected,foil))
 # Predeclared three-word carriers. No alignment search among multiple mentions.
 if len(e)!=3 or len(f)!=3 or e[0]!=f[0]or e[2]!=f[2]:raise ValueError("carrier contract")
 anchored=len(p)==3 and p[0]==e[0] and p[2]==e[2]
 return dict(sentence_exact=p==e,body_correct=anchored and p[1]==e[1],body_foil=anchored and p[1]==f[1],carrier_anchored=anchored,body_unscored=not anchored,strict_other=anchored and p[1]not in(e[1],f[1]))
