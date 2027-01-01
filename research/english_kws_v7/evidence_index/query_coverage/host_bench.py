"""Same 12-query synthetic CAL stream, host Torch only; no ARM timing claim."""
import sys,json,time
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,sha,H
from runtime import features,score
from head import Head
from train import ids
J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');S=J(P/'selection.json');t=J(P/'hidden-receipt.json');Z=np.load(P/'audio.npz');enc,mu,sd,esh=load_encoder('baseline')
 rr=[r for r in d['rows']if r['split']=='CAL'and r['root']=='piper'and r['condition']=='clean'][:12];parts=[]
 for r in rr:
  y=Z[r['key']]
  if H(y)!=r['pcm_sha']:raise ValueError('PCM')
  parts.extend([y,np.zeros(1600,np.int16)])
 x=np.concatenate(parts);Q=[ids(q)for f in S['held']['CAL']if f['intent']for q in f['phones']];out={}
 for a in ('endpoint','grid'):
  f=P/(a+'-head.pt');fit=J(P/(a+'-fit.json'))
  if sha(f)!=fit['head_sha']:raise ValueError('head')
  h=Head().eval();h.load_state_dict(torch.load(f,weights_only=True));st=h,enc,mu,sd,np.array(t['mean'],np.float32),np.array(t['std'],np.float32)
  g=features(st,x);e=np.arange(8,len(g)+1,4);score(st,g,e,Q);v=[]
  for _ in range(3):
   c=time.process_time();w=time.perf_counter();g=features(st,x);score(st,g,e,Q);v.append([(time.process_time()-c)*1000/(len(x)/16000),(time.perf_counter()-w)*1000/(len(x)/16000)])
  out[a]=dict(ms_cpu_wall_per_audio_sec=v,median=np.median(v,0).tolist(),frames=len(g),queries=len(Q),params=sum(p.numel()for p in enc.parameters())+sum(p.numel()for p in h.parameters()))
 (P/'host-bench-aggregate.json').write_text(json.dumps(dict(scope='Host Torch x86 single thread, same 12-query audio; no device RAM/CPU/timing qualification',audio_seconds=len(x)/16000,pcm_sha=H(x),arms=out),indent=2)+'\n')
 print(out)
if __name__=='__main__':main()
