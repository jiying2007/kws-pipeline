"""Query-conditioned ordered position emissions with explicit blank competition.
Known text tokens may be fully encoded; acoustic frames preserve causal state.
"""
import math,torch
from torch import nn
from query_net import QueryNet
class PositionNet(QueryNet):
 def __init__(self):
  super().__init__();self.pa=nn.Linear(32,24,bias=False);self.pt=nn.Linear(24,24,bias=False);self.blank=nn.Linear(32,1)
 def score_position(self,a,tok,h=None):
  b,t,d=a.shape;q=tok.shape[1];text,last,valid=self.encode_text(tok)
  logits=torch.einsum('bth,bqlh->bqtl',self.aq(a),self.tk(text))/math.sqrt(self.th)
  logits=logits.masked_fill(~valid[:,:,None,:],-1e4);w=logits.softmax(-1);ctx=torch.einsum('bqtl,bqlh->bqth',w,text)
  x=torch.cat([a[:,None].expand(-1,q,-1,-1),ctx,last[:,:,None].expand(-1,-1,t,-1)],-1).reshape(b*q,t,-1)
  y,h=self.fuse(x,h);z=y.reshape(b,q,t,-1)
  p=torch.einsum('bqth,bqlh->bqtl',self.pa(z),self.pt(text))/math.sqrt(24)
  p=p.masked_fill(~valid[:,:,None,:],-1e4);lp=torch.cat([self.blank(z),p],-1).log_softmax(-1)
  return self.event(y).reshape(b,q,t),torch.sigmoid(self.mask(y)).reshape(b,q,t,-1),lp,h
 def forward(self,x,tok):
  a,_=self.encode_audio(x);s,m,p,_=self.score_position(a,tok);return s,m,p
