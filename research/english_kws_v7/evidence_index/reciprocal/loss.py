"""Reciprocal interaction on actual crossed audio-query 2x2 matrices."""
import torch
from torch.nn import functional as F
def interaction(z):
    if z.ndim!=3 or z.shape[1:]!=(2,2):raise ValueError('matrix')
    return z[:,0,0]+z[:,1,1]-z[:,0,1]-z[:,1,0]
def balanced(z):
    pos=torch.stack((z[:,0,0],z[:,1,1]),1);neg=torch.stack((z[:,0,1],z[:,1,0]),1)
    return .5*F.softplus(-pos).mean()+.5*F.softplus(neg).mean()
def reciprocal(z):
    # Four row/column contrasts plus symmetric difference-in-differences.
    m=torch.stack((z[:,0,0]-z[:,0,1],z[:,1,1]-z[:,1,0],z[:,0,0]-z[:,1,0],z[:,1,1]-z[:,0,1]),1)
    return F.softplus(-m).mean()+.5*F.softplus(-interaction(z)).mean()
