"""Separate acoustic non-occurrence from event deadline (no oracle at deployment).
A same-query window overlapping the declared carrier is not a proven absent window.
"""
def acoustic_negative(row,query):
    if query!=row['positive']:return True
    return row['cut']<=row['start'] or row['lo']>=row['end']

def timing_valid(row,query,tail_samples=8000):
    return not acoustic_negative(row,query) and row['cut']<=row['end']+tail_samples

def acoustic_late_overlap(row,query,tail_samples=8000):
    return not acoustic_negative(row,query) and row['cut']>row['end']+tail_samples
