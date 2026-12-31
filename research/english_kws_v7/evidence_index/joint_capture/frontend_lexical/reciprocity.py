"""Acoustic reciprocity on exact CTC transcript scores; no fitting/threshold changes."""
import math
def paired_scores(a,b):
    """a,b contain correct/foil scores on respective A and B renderings."""
    A=float(a['score'])-float(a['foil_score'])
    B=float(b['foil_score'])-float(b['score'])
    if not all(math.isfinite(k)for k in (A,B)):raise ValueError('nonfinite')
    return dict(margin_A=A,margin_B=B,delta=A-B,midpoint=(A+B)/2,
                reciprocal=A>B,complete=A>0 and B<0,
                both_A=A>0 and B>0,both_B=A<0 and B<0)
