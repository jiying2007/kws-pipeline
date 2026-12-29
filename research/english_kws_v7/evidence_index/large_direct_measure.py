import sys,json,time
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;sys.path[:0]=['/tmp/v1269_input','v1134/public'];from input_adapter import Correction
from zipa_frontend import fbank_native
torch.set_num_threads(1);torch.set_num_interop_threads(1);Z=np.load('/tmp/v1268_teacher/train-pcm.npz');J=lambda p:json.load(open(p));ix=J('/tmp/v1269_input/train-freeze.json')['internal_val'];result={}
for arm in ('reconstruction','direct'):
 z=np.load(P/(arm+'.npz'));m=Correction(torch.tensor(z['mean']),torch.tensor(z['std']));m.load_state_dict({k:torch.tensor(v)for k,v in z.items()});m.eval();mx=0.;samples=0;sec=0.;calls=0
 with torch.no_grad():
  for i in ix:
   for tag in ('clean','noise'):
    pcm=Z[f'{i}|{tag}'];fb=fbank_native(pcm);x=torch.tensor(fb[None]);k=len(fb)//2;short=fbank_native(pcm[:k*160]);n=min(len(short)-2,k-2);assert np.array_equal(fb[:n],short[:n]);t=time.monotonic();a=m(x);sec+=time.monotonic()-t;b=m(torch.tensor(short[None]));mx=max(mx,float((a[0,:n]-b[0,:n]).abs().max()));samples+=len(pcm);calls+=1
 result[arm]=dict(actual_calls=calls,prefix_max_abs=mx,host_ms_per_audio_sec=sec*1000/(samples/16000),parameter_bytes=sum(t.numel()*t.element_size()for t in m.parameters()),buffer_bytes=sum(t.numel()*t.element_size()for t in m.buffers()),scope='CPU host correction only; fbank reflection-sensitive last 2 rows excluded, no ARM or C streaming runtime')
(P/'measure.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
