"""Pool reference-position soft alignments for matched ordinary speech training."""
import torch

def pool_position_logits(logits,position_weights):
    """[B,T,C], [B,T,K] with normalized nonnegative time weights per valid position."""
    if logits.ndim!=3 or position_weights.ndim!=3 or logits.shape[:2]!=position_weights.shape[:2] or min(logits.shape)<1 or not torch.isfinite(logits).all() or not torch.isfinite(position_weights).all() or (position_weights<0).any():raise ValueError("invalid alignment tensors")
    # Inactive positions must have zero mass; no implicit normalization of bad weights.
    sums=position_weights.sum(1);active=sums>0
    if not torch.allclose(sums[active],torch.ones_like(sums[active]),atol=1e-5,rtol=0.):raise ValueError("position weights not normalized")
    return position_weights.transpose(1,2)@logits,active

def matched_js(logits,active,groups=3):
    """Mean JS across matched rendering positions, excluding padded positions.

    Items must be ordered by group then renderer with identical active mask.
    """
    if logits.ndim!=3 or active.shape!=logits.shape[:2] or active.dtype!=torch.bool or type(groups)!=int or groups<2 or logits.shape[0]%groups or not torch.isfinite(logits).all():raise ValueError("invalid matched group")
    g,k,c=logits.shape[0]//groups,logits.shape[1],logits.shape[2];lp=logits.reshape(g,groups,k,c).log_softmax(-1);mask=active.reshape(g,groups,k)
    if not torch.equal(mask,mask[:,:1].expand_as(mask)) or not mask.any():raise ValueError("incomplete matched positions")
    mean=torch.logsumexp(lp,1)-torch.log(lp.new_tensor(float(groups)))
    js=(lp.exp()*(lp-mean[:,None])).sum(-1).mean(1)
    return js[mask[:,0]].mean()
