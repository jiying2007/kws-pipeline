"""Host CPU and wall for direct ordered path scan on identical 20s CAL prefix."""
from stream import *
import time,resource
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 keys,Q,ss=read_streams();pcm=ss['piper|clean']['pcm'][:320000];enc,mu,sd,base=load_encoder('baseline');out={}
 for a in ARMS:
  if a=='frozen':m=enc
  else:
   f=B/(a+'-model.pt');t=J(B/(a+'-fit.json'))
   if sha(f)!=t['sha']or t['base_encoder_sha']!=base:raise ValueError('fit')
   m=Local(64).eval();m.load_state_dict(torch.load(f,weights_only=True))
  times=[]
  for i in range(4):
   w=time.perf_counter();c=time.process_time()
   with torch.no_grad():lp=log_softmax(m(torch.tensor((extract(pcm)-mu)/sd)[None])[0],dim=-1).numpy()
   ends=np.arange(8,len(lp)+1,4);z=np.asarray([slot_scores(lp,q,ends)for q in Q]);v=dict(cpu_ms_per_audio_s=(time.process_time()-c)*1000/20,wall_ms_per_audio_s=(time.perf_counter()-w)*1000/20)
   if i:times.append(v)
  out[a]={k:float(np.median([x[k]for x in times]))for k in times[0]}
 (P/'host-aggregate.json').write_text(json.dumps(dict(scope='x86 host Python/Torch/Numpy feature+encoder+12 query joint all64/recent4, 20s exposed CAL prefix, 1 torch thread, three repeats; not ARM or SSC305, concurrent observer may affect wall',audio_seconds=20,queries=len(Q),peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,arms=out),indent=2)+'\n')
 print(out)
if __name__=='__main__':main()
