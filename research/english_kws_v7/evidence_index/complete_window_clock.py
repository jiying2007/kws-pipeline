"""Window-based bounded-lookahead clock; every output has explicit availability."""
import numpy as np
def complete_window_clock(samples,window=1920,hop=1280,inner_stride=80,first=4,group=4,groups=4):
    if any(type(v) is not int for v in (samples,window,hop,inner_stride,first,group,groups)):
        raise ValueError('integer geometry required')
    if samples<0 or min(window,hop,inner_stride,group,groups)<=0 or first<0 or hop!=group*groups*inner_stride or (first+group*groups-1)*inner_stride>=window:raise ValueError('invalid geometry')
    starts=np.arange(0,max(samples-window+1,0),hop,dtype=np.int64)
    centers=starts[:,None]+(2*(first+np.arange(groups)*group)+group-1)*inner_stride//2
    releases=np.broadcast_to(starts[:,None]+window,centers.shape)
    return starts,centers.reshape(-1),releases.reshape(-1)
def causal_available(releases,arrived):
    releases=np.asarray(releases)
    if releases.ndim!=1 or (len(releases)>1 and np.any(releases[1:]<releases[:-1])) or arrived<0:raise ValueError('invalid releases')
    return int(np.searchsorted(releases,arrived,side='right'))
