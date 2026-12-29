"""Exact explicit-phone input receipt and seed-independent pair validation."""
def single_deletion(full,deleted,token):
    if not full or not deleted or len(full)!=len(deleted)+1:raise ValueError('length')
    loc=[i for i,v in enumerate(full)if v==token and full[:i]+full[i+1:]==deleted]
    if len(loc)!=1:raise ValueError('not unique deletion')
    return loc[0]
def verify_noop(reference,probe):
    if reference.shape!=probe.shape or reference.dtype!=probe.dtype or reference.tobytes()!=probe.tobytes():
        raise ValueError("waveform no-op mismatch")
