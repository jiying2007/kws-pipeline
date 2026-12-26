"""Physical support projection from 20-ms HuBERT convolution frames to
40-ms causal stacked-mel ticks. Teacher encoder remains noncausal; matching
physical support does not establish acoustic boundary truth or causality."""
import numpy as np

def overlap_pool(prob,student_ticks,teacher_stride=320,teacher_width=400,student_stride=640,student_width=880):
    p=np.asarray(prob,dtype=float)
    if p.ndim!=2 or not len(p)or not np.isfinite(p).all()or np.any(p<0)or not np.allclose(p.sum(1),1,atol=1e-7,rtol=0):raise ValueError('bad teacher posterior')
    if any(type(v)!=int or v<1 for v in (student_ticks,teacher_stride,teacher_width,student_stride,student_width)):raise ValueError('bad clocks')
    out=np.empty((student_ticks,p.shape[1]))
    ts=np.arange(len(p))*teacher_stride;te=ts+teacher_width
    for i in range(student_ticks):
        a=i*student_stride;b=a+student_width
        overlap=np.maximum(0,np.minimum(te,b)-np.maximum(ts,a))
        if not overlap.sum():raise ValueError('uncovered student tick')
        out[i]=overlap@p/overlap.sum()
    return out

def project_span(start,end,student_ticks,min_ticks,pad_ticks=2,teacher_stride=320,teacher_width=400,student_stride=640,student_width=880):
    """Teacher indices [start,end); choose student centers in physical teacher
    support then fixed context pad, expand symmetrically to CTC reachability.
    Return [lo,hi), and number of extra ticks needed for reachability."""
    vals=(start,end,student_ticks,min_ticks,pad_ticks,teacher_stride,teacher_width,student_stride,student_width)
    if any(type(v)!=int for v in vals)or not 0<=start<end or not 1<=min_ticks<=student_ticks or pad_ticks<0 or min(teacher_stride,teacher_width,student_stride,student_width)<1:raise ValueError('bad teacher span')
    a=start*teacher_stride;b=(end-1)*teacher_stride+teacher_width
    center=np.arange(student_ticks)*student_stride+(student_width-1)/2
    keep=np.flatnonzero((center>=a)&(center<b))
    if not len(keep):keep=np.array([int(np.argmin(abs(center-(a+b)/2)))])
    lo=max(0,int(keep[0])-pad_ticks);hi=min(student_ticks,int(keep[-1])+1+pad_ticks)
    expand=max(0,min_ticks-(hi-lo));need=expand
    while need:
        if lo>0:lo-=1;need-=1
        if need and hi<student_ticks:hi+=1;need-=1
        if need and lo==0 and hi==student_ticks:raise ValueError('span unreachable')
    return lo,hi,expand
