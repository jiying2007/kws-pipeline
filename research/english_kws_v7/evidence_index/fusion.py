"""Direct ZIPA fusion-band oracle, not a deployable noise correction."""
import torch
def bands(widths):
    if not widths or any(type(i) is not int or i<=0 for i in widths):raise ValueError("invalid encoder widths")
    out=[(len(widths)-1,0,widths[-1])];d=widths[-1]
    for i in range(len(widths)-2,-1,-1):
        if widths[i]>d:out.append((i,d,widths[i]));d=widths[i]
    return tuple(out)
def mix(clean,noisy,regions,mask):
    if clean.shape!=noisy.shape or clean.ndim!=3:raise ValueError("same physical frame grid required")
    if type(mask) is not int or not 0<=mask<2**len(regions):raise ValueError("mask out of range")
    cursor=0;pieces=[]
    for j,(_,lo,hi) in enumerate(regions):
        if lo!=cursor or hi<=lo or hi>clean.shape[-1]:raise ValueError("non-covering fusion bands")
        pieces.append((clean if mask&(1<<j) else noisy)[...,lo:hi]);cursor=hi
    if cursor!=clean.shape[-1]:raise ValueError("incomplete fusion")
    return torch.cat(pieces,dim=-1)
