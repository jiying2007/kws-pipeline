import sys,json,time,hashlib
from pathlib import Path
import numpy as np,torch
from input_adapter import Correction,Surrogate
sys.path.insert(0,'v1134/public')
from zipa_frontend import fbank_native
P=Path('/tmp/v1269_input');B=Path('/tmp/v1268_teacher');J=lambda p:json.load(open(p))
torch.set_num_threads(1);torch.set_num_interop_threads(1)
Z=np.load(B/'train-pcm.npz');Y=np.load(B/'train-logp.npz');F=J(P/'train-freeze.json')
z=np.load(P/'surrogate.npz');s=Surrogate(torch.tensor(z['mean']),torch.tensor(z['std']));s.load_state_dict({k:torch.tensor(v)for k,v in z.items()});s.eval()
m={};stats={}
for arm in ('reconstruction','task'):
 z=np.load(P/(arm+'.npz'));a=Correction(torch.tensor(z['mean']),torch.tensor(z['std']));a.load_state_dict({k:torch.tensor(v)for k,v in z.items()});m[arm]=a.eval();stats[arm]={'prefix_max':0.,'samples':0,'seconds':0.,'calls':0,'param_bytes':sum(v.numel()*v.element_size()for v in a.parameters()),'buffer_bytes':sum(v.numel()*v.element_size()for v in a.buffers())}
conf=np.zeros((2,2),int);tokens=[0,0];total=[0,0];err=[]
with torch.no_grad():
 for i in F['internal_val']:
  for tag in ('clean','noise'):
   k=f'{i}|{tag}';pcm=Z[k];fb=fbank_native(pcm);x=torch.tensor(fb[None]);lp=s(x,torch.tensor([len(fb)]))[0].numpy();q=Y[k].argmax(-1);p=lp.argmax(-1);assert len(p)==len(q)
   for t in (0,1):
    idx=(q==0) if t==0 else (q!=0);tokens[t]+=int((p[idx]==q[idx]).sum());total[t]+=int(idx.sum())
   for a,model in m.items():
    if len(fb)<35:continue
    k2=len(fb)//2;short=fbank_native(pcm[:k2*160]);n=min(len(short)-2,k2-2);assert n>0
    raw=float(np.max(abs(fb[:n]-short[:n])));assert raw==0
    t=time.monotonic();v=model(x);stats[a]['seconds']+=time.monotonic()-t;stats[a]['samples']+=len(pcm);stats[a]['calls']+=1
    b=model(torch.tensor(short[None]));d=float((v[0,:n]-b[0,:n]).abs().max());stats[a]['prefix_max']=max(stats[a]['prefix_max'],d)
for v in stats.values():v['host_ms_per_audio_sec']=v['seconds']*1000/(v['samples']/16000)
out=dict(surrogate_blank_total=total[0],surrogate_blank_correct=tokens[0],surrogate_nonblank_total=total[1],surrogate_nonblank_correct=tokens[1],adapters=stats,scope='TRAIN internal held, native fbank last two reflection-sensitive rows excluded. Actual CPU host time incl correction only, no ARM or full streaming implementation. Surrogate nonblank argmax separate from blank.')
(P/'measure.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
