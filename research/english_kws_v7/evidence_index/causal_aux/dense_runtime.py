"""Export exact ordered FP32 model weights and compare compiled C11 recurrence."""
import json,hashlib,ctypes,time
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def flatten(state):
 names=['inp.weight','inp.bias']
 for i in range(5):
  names.extend('blocks.'+str(i)+'.'+s for s in ('dw.weight','dw.bias','pw.weight','pw.bias','norm.weight','norm.bias'))
 names+=['own.weight','own.bias','pres.weight','pres.bias'];assert set(names)==set(state)
 return np.concatenate([state[n].detach().cpu().numpy().reshape(-1)for n in names]).astype('<f4')
def main():
 lib=ctypes.CDLL(str(P/'runtime.so'));lib.aux_state_bytes.restype=ctypes.c_size_t;lib.aux_weight_count.restype=ctypes.c_size_t
 ptr=np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS');lib.aux_reset.argtypes=[ctypes.c_void_p];lib.aux_process.argtypes=[ptr,ctypes.c_void_p,ptr,ptr,ptr,ctypes.c_size_t];lib.aux_process.restype=None
 F={'arms':{'dense_bg_qualified':J(P/'dense-fit-receipt.json')}};D=J(P/'manifest.json');E={'arms':{'dense_bg_qualified':J(P/'dense-eval-receipt.json')}};Z=np.load(P/'features.npz');mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);out={}
 for arm,m in F['arms'].items():
  f=P/(arm+'-model.pt');assert sha(f)==m['model_sha'];ckpt=torch.load(f,weights_only=False);w=flatten(ckpt['state']);assert len(w)==lib.aux_weight_count()==m['params'];outf=P/(arm+'-weights.f32');w.tofile(outf)
  z=np.load(P/(arm+'-post.npz'));assert sha(P/(arm+'-post.npz'))==E['arms'][arm]['post_sha'];n=0;mx=0.;calls=0;diff=0;tt=0;chunks=0
  for r in D['rows']:
   if r['split']!='CHECK':continue
   raw=Z[r['key']];x=np.ascontiguousarray(np.repeat(((raw.mean(1)-ckpt['energy_mu'])/ckpt['energy_sd'])[:,None],40,axis=1)if arm=='energy_only'else(raw-mu)/sd,np.float32);q=np.array(r['query'],np.float32);o=np.zeros((len(x),2),np.float32);s=ctypes.create_string_buffer(lib.aux_state_bytes());lib.aux_reset(s);t=time.perf_counter();lib.aux_process(w,s,x,q,o,len(x));tt+=time.perf_counter()-t
   p=z[r['key']];assert p.shape==o.shape;mx=max(mx,float(np.max(abs(p-o))));diff+=int(np.sum((p>=0)!=(o>=0)));n+=len(x);calls+=1
   if calls<=8:
    v=np.empty_like(o);s=ctypes.create_string_buffer(lib.aux_state_bytes());lib.aux_reset(s);a=len(x)//3;lib.aux_process(w,s,x[:a],q,v[:a],a);lib.aux_process(w,s,x[a:],q,v[a:],len(x)-a);assert np.array_equal(v,o);chunks+=1
  assert mx<.002;out[arm]=dict(weights=len(w),weight_bytes=w.nbytes,weight_sha=sha(outf),state_bytes=lib.aux_state_bytes(),actual_frames=n,actual_clips=calls,max_abs_logit_diff=mx,sign_diff=diff,chunk_bitwise_parity=chunks,host_c_seconds=tt,host_ms_per_audio_s=tt*1000/(n*.01))
  print(arm,out[arm],flush=True)
 (P/'dense-runtime-aggregate.json').write_text(json.dumps(dict(scope='C11 FP32 neural readout only, normalized logmel input; no C frontend, end-device, memory allocator or real-time SSC305 claim.',network_macs_per_frame=14688,arms=out),indent=2)+'\n')
if __name__=='__main__':main()
