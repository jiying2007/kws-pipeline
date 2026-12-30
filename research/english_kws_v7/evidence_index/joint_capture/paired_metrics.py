"""Matched-view acoustic diagnostics and conservative, exposed-pool gate fitting."""
import math
import numpy as np
def fit_gate(unrelated_max,near_peaks,near_rate=.05):
    """Gate at nextafter max of unrelated and near limits. Ties conservatively excluded.
    Near peaks are one per physical query opportunity, not frame counts.
    This is an exposed calibration heuristic, not a statistical FAR bound.
    """
    if not 0<=near_rate<1 or not math.isfinite(unrelated_max):raise ValueError('bad calibration')
    peaks=sorted(map(float,near_peaks),reverse=True)
    if any(not math.isfinite(v)for v in peaks):raise ValueError('nonfinite peak')
    allowed=int(near_rate*len(peaks))
    near_limit=peaks[allowed] if peaks else -1000.
    threshold=float(np.nextafter(max(unrelated_max,near_limit),np.inf))
    return threshold,dict(unrelated_max=float(unrelated_max),near_opportunities=len(peaks),allowed_5pct=allowed,near_limit=near_limit)
def paired_counts(clean,noisy):
    """The two views must share physical identifiers; missing/extra rows fail closed."""
    if set(clean)!=set(noisy):raise ValueError('unmatched paired population')
    result={'retained':0,'lost':0,'gained':0,'neither':0}
    for k,a in clean.items():
        b=noisy[k];result['retained' if a and b else 'lost' if a else 'gained' if b else 'neither']+=1
    return result
