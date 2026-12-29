"""Physical availability of contiguous delayed teacher-label blocks.
No frame may use a teacher with more visible samples than its student decision.
"""
def dense_blocks(total_ticks,native_end,*,stride=4,lag=4,first=560,hop=320,leading=3200,extra=2560):
    if any(type(x)is not int for x in (total_ticks,native_end,stride,lag,first,hop,leading,extra)) or min(total_ticks,stride,lag,first,hop)<=0 or min(leading,extra)<0 or native_end<leading:
        raise ValueError('invalid clock')
    if lag<stride:raise ValueError('lag must cover the full teacher block')
    out=[]
    for student in range(lag,total_ticks-stride+1,stride):
        cut=first+hop*student
        if leading<=cut<=native_end+extra:
            out.append((cut,student-lag,student,stride))
    return out
