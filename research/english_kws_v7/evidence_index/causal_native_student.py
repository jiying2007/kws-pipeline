"""CPU research native-phone student; training and host use only.

Four 10 ms frames are packed into one 40 ms clock tick, with a final partial
group padded only at utterance end. No future frames beyond the current group.
The teacher is noncausal, so equal clocks do not imply equal receptive fields.
"""
import torch
from torch import nn
from torch.nn import functional as F

def pack_four_frames(feat):
    if feat.ndim!=2 or feat.shape[1]!=80 or not len(feat) or not torch.isfinite(feat).all():
        raise ValueError('expected finite T x 80 original filterbank')
    x=feat.reshape(-1,40,2).mean(-1)
    n=(-len(x))%4
    if n:x=torch.cat((x,x.new_zeros(n,40)),0)
    return x.reshape(-1,160)

class NativeStudent(nn.Module):
    def __init__(self,hidden=48,classes=75):
        super().__init__()
        self.conv=nn.Conv1d(160,hidden,3)
        self.gru=nn.GRU(hidden,hidden,batch_first=True)
        self.out=nn.Linear(hidden,classes)
    def forward(self,x):
        a=F.relu(self.conv(F.pad(x.transpose(1,2),(2,0)))).transpose(1,2)
        return self.out(self.gru(a)[0]).log_softmax(-1)
    def stream(self,x,state=None):
        """Incremental already-packed inputs. Caller owns/reset state per stream.

        No end-of-stream padding is introduced here; pack/flush is an
        independent frontend operation. Same causal Conv/GRU parameters as
        forward. Return detached history only when calling in inference mode.
        """
        if x.ndim!=3 or x.shape[2]!=160 or x.shape[1]<1:
            raise ValueError("expected B x T x 160 packed frames")
        if state is None:
            history=x.new_zeros((x.shape[0],2,160));hidden=None
        else:
            history,hidden=state
            if history.shape!=(x.shape[0],2,160) or hidden.shape!=(1,x.shape[0],self.gru.hidden_size):
                raise ValueError("stream state shape mismatch")
        z=torch.cat((history,x),dim=1)
        a=F.relu(self.conv(z.transpose(1,2))).transpose(1,2)
        y,hidden=self.gru(a,hidden)
        return self.out(y).log_softmax(-1),(z[:,-2:],hidden)

def masked_teacher_kl(student,teacher,lengths):
    if student.ndim!=3 or teacher.shape!=student.shape or lengths.ndim!=1 or len(lengths)!=len(student) or not torch.isfinite(student).all() or not torch.isfinite(teacher).all():raise ValueError('bad posterior shapes')
    if torch.any(lengths<=0) or torch.any(lengths>student.shape[1]):raise ValueError('invalid clocks')
    mask=torch.arange(student.shape[1],device=student.device)[None,:]<lengths.to(student.device)[:,None]
    if torch.max(torch.abs(teacher[mask].logsumexp(-1)))>1e-4 or torch.max(torch.abs(student[mask].logsumexp(-1)))>1e-4:raise ValueError('unnormalized log posterior')
    kl=(teacher.exp()*(teacher-student)).sum(-1)
    return kl[mask].mean()
