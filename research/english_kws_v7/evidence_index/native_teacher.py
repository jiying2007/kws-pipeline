"""Freeze the published CTC-only model composition, excluding training/RNNT code.
Strictly require published state dict keys. Original encoder/subsampling weight names.
"""
import sys
from pathlib import Path
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent/'eval_native'))
from scaling import ScheduledFloat
from scaling_converter import convert_scaled_to_non_scaled
from zipformer import Zipformer2
from subsampling import Conv2dSubsampling
class Small(nn.Module):
 def __init__(self):
  super().__init__()
  self.encoder_embed=Conv2dSubsampling(in_channels=80,out_channels=192,dropout=ScheduledFloat((0.,.3),(20000.,.1)))
  self.encoder=Zipformer2(output_downsampling_factor=1,downsampling_factor=(1,2,4,8,4,2),num_encoder_layers=(2,2,3,4,3,2),encoder_dim=(192,256,384,512,384,256),encoder_unmasked_dim=(192,192,256,256,256,192),query_head_dim=(32,),pos_head_dim=(4,),value_head_dim=(12,),pos_dim=48,num_heads=(4,4,4,8,4,4),feedforward_dim=(512,768,1024,1536,1024,768),cnn_module_kernel=(31,31,15,15,15,31),dropout=ScheduledFloat((0.,.3),(20000.,.1)),warmup_batches=4000.,causal=False,chunk_size=(16,32,64,-1),left_context_frames=(64,128,256,-1))
  self.ctc_output=nn.Sequential(nn.Dropout(.1),nn.Linear(512,127),nn.LogSoftmax(-1))
 def forward(self,x,n):
  if self.training or x.ndim!=3 or len(x)!=1 or len(n)!=1 or int(n[0])!=x.shape[1]:raise ValueError("frozen eval singleton only")
  x,n=self.encoder_embed(x,n)
  mask=torch.arange(x.shape[1],device=x.device)[None,:]>=n[:,None]
  z,l=self.encoder(x.permute(1,0,2),n,mask)
  if z.shape[0]!=int(l[0]):raise ValueError("native output length mismatch")
  return self.ctc_output(z.permute(1,0,2)),l
def prepare(m):
 m.eval();m.requires_grad_(False)
 before=set(m.state_dict())
 convert_scaled_to_non_scaled(m,inplace=True,is_onnx=False)
 after=set(m.state_dict())
 if before!=after:raise ValueError(('state changed',before-after,after-before))
 return m
