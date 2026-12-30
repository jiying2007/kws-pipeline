"""Order-sensitive known-phoneme-conditioned streaming query detector and attenuation heads.
Full text query is known before input; acoustic state is strictly causal.
"""
import math,torch
from torch import nn
class QueryNet(nn.Module):
 def __init__(self,features=128,audio_hidden=48,text_hidden=24,query_hidden=32,bands=32):
  super().__init__();self.audio=nn.GRU(features,audio_hidden,batch_first=True)
  self.emb=nn.Embedding(40,16,padding_idx=0);self.text=nn.GRU(16,text_hidden,batch_first=True)
  self.aq=nn.Linear(audio_hidden,text_hidden,bias=False);self.tk=nn.Linear(text_hidden,text_hidden,bias=False)
  self.fuse=nn.GRU(audio_hidden+2*text_hidden,query_hidden,batch_first=True)
  self.event=nn.Linear(query_hidden,1);self.mask=nn.Linear(query_hidden,bands);self.th=text_hidden
 def encode_audio(self,x,h=None):return self.audio(x,h)
 def encode_text(self,tok):
  # tok B,Q,L, queries pre-known, no padding contributes to summary or attention.
  b,q,l=tok.shape;flat=tok.reshape(b*q,l);v=flat.ne(0);length=v.sum(1);assert torch.all(length>0)
  h,_=self.text(self.emb(flat));last=h[torch.arange(b*q,device=h.device),length-1]
  return h.reshape(b,q,l,self.th),last.reshape(b,q,self.th),v.reshape(b,q,l)
 def score(self,a,tok,h=None,ignore_query=False):
  b,t,d=a.shape;q=tok.shape[1];text,last,valid=self.encode_text(tok)
  if ignore_query:
   ctxt=torch.zeros((b,q,t,self.th),dtype=a.dtype,device=a.device);last=torch.zeros_like(last)
  else:
   logits=torch.einsum('bth,bqlh->bqtl',self.aq(a),self.tk(text))/math.sqrt(self.th)
   logits=logits.masked_fill(~valid[:,:,None,:],-1e4);w=logits.softmax(-1)
   ctxt=torch.einsum('bqtl,bqlh->bqth',w,text)
  x=torch.cat([a[:,None].expand(-1,q,-1,-1),ctxt,last[:,:,None].expand(-1,-1,t,-1)],-1).reshape(b*q,t,-1)
  y,h=self.fuse(x,h);return self.event(y).reshape(b,q,t),torch.sigmoid(self.mask(y)).reshape(b,q,t,-1),h
 def forward(self,x,tok,ignore_query=False):
  a,_=self.encode_audio(x);events,masks,_=self.score(a,tok,ignore_query=ignore_query);return events,masks
