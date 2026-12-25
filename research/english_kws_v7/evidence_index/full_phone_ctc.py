"""Full-output readout extension and finite dictionary pronunciation marginal CTC."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class ExpandedHead(nn.Module):
    def __init__(self,base,additional,initial_bias=-12.):
        super().__init__()
        if not isinstance(base,nn.Linear) or type(additional)!=int or additional<1 or not math.isfinite(initial_bias):raise ValueError("invalid expansion")
        self.base=base
        self.added=nn.Linear(base.in_features,additional)
        nn.init.zeros_(self.added.weight);nn.init.constant_(self.added.bias,initial_bias)
    def forward(self,x):return torch.cat((self.base(x),self.added(x)),dim=-1)

def phrase_ctc(lp,lengths,alternatives,*,blank=0,marginal=True):
    """T,B,C normalized logits, distinct exact utterance reference paths.

    All alternatives must be reachable. Uniform prior marginal uses a fixed
    denominator K, and length normalization uses mean predeclared length,
    including the single-reference comparison, independent of prediction.
    """
    if lp.ndim!=3 or lengths.ndim!=1 or len(lengths)!=lp.shape[1] or len(alternatives)!=len(lengths) or not torch.isfinite(lp).all() or type(marginal)!=bool:raise ValueError("invalid batch")
    ids=[];seq=[];sizes=[];norm=[]
    for i,group in enumerate(alternatives):
        paths=[tuple(a) for a in group]
        if not paths or len(set(paths))!=len(paths) or len(paths)>16:raise ValueError("invalid or duplicate paths")
        l=int(lengths[i]);norm.append(sum(map(len,paths))/len(paths))
        for path in paths:
            if not path or any(type(p)!=int or p==blank or not 0<=p<lp.shape[2] for p in path) or len(path)+sum(a==b for a,b in zip(path,path[1:]))>l:raise ValueError("unsupported/unreachable path")
        use=paths if marginal else paths[:1];sizes.append(len(use));ids.extend([i]*len(use));seq.extend(use)
    index=torch.tensor(ids,dtype=torch.long,device=lp.device);lens=torch.tensor([len(a) for a in seq],dtype=torch.long)
    targets=torch.tensor([p for a in seq for p in a],dtype=torch.long,device=lp.device)
    loss=F.ctc_loss(lp.index_select(1,index),targets,lengths[index.cpu()] if lengths.device.type=='cpu' else lengths[index],lens,blank=blank,reduction='none',zero_infinity=False)
    if not torch.isfinite(loss).all():raise ValueError("nonfinite path loss")
    z=[];offset=0
    for n,k in zip(sizes,norm):
        part=loss[offset:offset+n];offset+=n
        z.append((-torch.logsumexp(-part,dim=0)+math.log(n))/k)
    return torch.stack(z).mean()
