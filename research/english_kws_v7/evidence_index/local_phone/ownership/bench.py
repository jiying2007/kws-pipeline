"""Host benchmark on identical 20 s exposed fresh-board prefix; not ARM."""
from evaluate import *
import resource
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ms,mu,sd,fit=models();d=J(P/'check-manifest.json');Z=np.load(P/'check-audio.npz')
 r=[r for r in d['rows']if r['root']=='piper'and r['condition']=='clean'];pcm=np.concatenate([Z[x['pcm_key']]for x in r])[:320000]
 qs={r['family']:[ids(q)for q in r['qs']]for r in r if r['intent']};Q=[list(q)for _,v in sorted(qs.items())for q in v];out={}
 for a,m in ms.items():
  results=[]
  for i in range(4):
   st=time.process_time();wt=time.perf_counter()
   with torch.no_grad():lp=log_softmax(m(torch.tensor((extract(pcm)-mu)/sd)[None])[0],dim=-1).numpy()
   ends=np.arange(8,len(lp)+1,4);base=time.process_time()-st;basew=time.perf_counter()-wt;u=time.process_time();w=time.perf_counter()
   z=[raw_competing(lp,q,ends)for q in Q];sc=time.process_time()-u;scw=time.perf_counter()-w
   if i:results.append([base,basew,sc,scw])
  out[a]=(np.median(results,axis=0)*1000/(len(pcm)/16000)).tolist()
 (P/'host-aggregate.json').write_text(json.dumps(dict(scope='host Python/NumPy/Torch feature+encoder and raw plus same-window deletion score, 1 thread, 20s prefix, three repeats; concurrent teacher/eval may affect wall',columns=['encoder_cpu_ms_per_s','encoder_wall_ms_per_s','score_cpu_ms_per_s','score_wall_ms_per_s'],queries=len(Q),audio_seconds=len(pcm)/16000,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,arms=out),indent=2)+'\n');print(out)
if __name__=='__main__':main()
