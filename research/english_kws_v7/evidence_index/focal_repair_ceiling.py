"""Strict one-position repair ceiling for exposed phoneme strings, not a decoder."""
def classify_focal_repair(reference, prediction, focal_index, mate):
    r=tuple(reference);p=tuple(prediction)
    if not isinstance(focal_index,int) or isinstance(focal_index,bool) or not 0<=focal_index<len(r):
        raise ValueError("valid annotated focus position required")
    if mate==r[focal_index]:raise ValueError("distinct contrast mate required")
    if p==r:return "exact"
    if p==r[:focal_index]+(mate,)+r[focal_index+1:]:return "focal_flip_only"
    if p==r[:focal_index]+r[focal_index+1:]:return "focal_omit_only"
    return "residual"
