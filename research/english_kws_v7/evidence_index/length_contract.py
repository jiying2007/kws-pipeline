"""Length-conditioned fixed operating points for ordinary research, never target acceptance."""
import math
def log_evidence(mass,length,normalize=False):
    if type(length) is not int or length<=0 or not math.isfinite(mass) or not 0<=mass<=1:
        raise ValueError('invalid CTC score')
    return math.log(mass)/(length if normalize else 1) if mass else -math.inf
def strict_cutoff(negatives):
    v=list(negatives)
    if not v or any(not math.isfinite(x) and x!=-math.inf for x in v):
        raise ValueError('invalid negative calibration')
    p=max(v)
    return None if p==-math.inf else math.nextafter(p,math.inf)
def contrastive(full,alternatives):
    if not math.isfinite(full):return -math.inf
    if not alternatives or any(not math.isfinite(a) and a!=-math.inf for a in alternatives):
        raise ValueError('invalid competitor')
    return full if full>max(alternatives) else -math.inf
