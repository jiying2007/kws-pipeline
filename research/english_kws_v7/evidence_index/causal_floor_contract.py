"""Dependency-free geometry and top-dB contracts for causal log-Mel features."""
def pcm_support(frames, fft=512, hop=160):
    if min(frames,fft,hop)<=0:
        raise ValueError("positive geometry required")
    return fft+(frames-1)*hop

def unused_tail(samples,fft=512,hop=160):
    if fft<=0 or hop<=0 or samples<fft:
        raise ValueError("invalid geometry")
    return (samples-fft)%hop

def clipped_tail(rows, tail_frames, top_db=80., *, reference='local'):
    if not rows or not 0<tail_frames<=len(rows) or top_db<=0:
        raise ValueError("invalid geometry")
    if reference not in ('local','history'):
        raise ValueError("invalid reference")
    tail=rows[-tail_frames:]
    ref=tail if reference=='local' else rows
    floor=max(max(row) for row in ref)-top_db
    return [[max(x,floor)for x in row]for row in tail]
