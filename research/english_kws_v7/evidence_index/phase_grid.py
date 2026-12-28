"""Exact phase-grid interleaving of cached acoustic features.

The dense time grid samples several shifted encoder inputs; it does not imply
that the receptive field is narrower or that the encoder is streamable.
"""
import numpy as np

def interleave_phase_grid(phases, stride, offsets, *, native_count=None):
    """Return dense features and nearest-native control on the exact same grid.

    offsets are extra *left* padding in samples, phase zero is native.
    Output is cropped to the native first and last centers. The nearest-native
    control chooses the earlier native frame on exact ties.
    """
    if (not isinstance(stride,int) or stride<=0 or not offsets or offsets[0]!=0
        or len(offsets)!=len(phases) or stride%len(offsets)
        or list(offsets)!=list(range(0,stride,stride//len(offsets)))):
        raise ValueError("uniform phase geometry required")
    mats=[np.asarray(x) for x in phases]
    if any(a.ndim!=2 or not len(a) or not np.isfinite(a).all() or a.shape[1]!=mats[0].shape[1] for a in mats):
        raise ValueError("invalid phase features")
    n=len(mats[0])
    if native_count is not None and native_count!=n:raise ValueError("native size mismatch")
    step=stride//len(offsets);grid=np.arange(0,(n-1)*stride+1,step,dtype=np.int64)
    dense=np.empty((len(grid),mats[0].shape[1]),dtype=np.result_type(*mats))
    for phase,offset in zip(mats,offsets):
        ix=np.flatnonzero((grid+offset)%stride==0);j=(grid[ix]+offset)//stride
        if len(j) and j.max()>=len(phase):raise ValueError("missing shifted frame")
        dense[ix]=phase[j]
    j=(2*grid+stride-1)//(2*stride)
    control=mats[0][j]
    return dense,control,grid

def nearest_grid_indices(times, grid):
    times=np.asarray(times,dtype=np.float64);grid=np.asarray(grid,dtype=np.float64)
    if times.ndim!=1 or grid.ndim!=1 or not len(grid) or not np.isfinite(times).all() or not np.isfinite(grid).all() or np.any(np.diff(grid)<=0):raise ValueError("invalid grid")
    return np.abs(times[:,None]-grid[None,:]).argmin(1)
