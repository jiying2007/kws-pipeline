"""Two causal phone tracks. Whole-utterance permutation assignment, never local switching."""
import torch
from torch import nn
def assignment_loss(cost):
    """cost B x 2 predicted tracks x 2 references; one choice per utterance."""
    if cost.ndim!=3 or cost.shape[1:]!=(2,2):raise ValueError("two-track cost shape")
    direct=cost[:,0,0]+cost[:,1,1];swap=cost[:,0,1]+cost[:,1,0]
    return torch.minimum(direct,swap).mean()/2,swap<direct
class TrackNet(nn.Module):
    def __init__(self,features=128,hidden=96,classes=40):
        super().__init__()
        self.shared=nn.GRU(features,hidden,batch_first=True)
        self.tracks=nn.ModuleList([nn.GRU(hidden,64,batch_first=True)for _ in range(2)])
        self.phones=nn.ModuleList([nn.Linear(64,classes)for _ in range(2)])
        self.activity=nn.ModuleList([nn.Linear(64,1)for _ in range(2)])
    def forward(self,x,state=None):
        a,h=self.shared(x,None if state is None else state[0]);o=[];v=[];st=[h]
        for j,g in enumerate(self.tracks):
            z,s=g(a,None if state is None else state[j+1]);st.append(s);o.append(self.phones[j](z).log_softmax(-1));v.append(self.activity[j](z).squeeze(-1))
        return torch.stack(o,1),torch.stack(v,1),tuple(st)
