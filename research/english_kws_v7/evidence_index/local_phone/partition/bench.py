"""Host resource check: same prefix, model, bank, raw+partition. No ARM claim."""
from evaluate_fresh import *
import time,resource
from background import sparse_score_bank
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);m,mu,sd,b=base_model();arm=sys.argv[1]
 if arm!='baseline':
  fp=P/(arm+'-model.pt');f=J(P/(arm+'-fit.json'))
  if sha(fp)!=f['sha'] or f['base']!=b:raise ValueError('candidate')
  m.load_state_dict(torch.load(fp,weights_only=True))
 m.eval();d=J(P/'check-manifest.json');Z=np.load(P/'check-audio.npz');rs=[r for r in d['rows']if r['root']=='piper'and r['condition']=='clean'];pcm=np.concatenate([Z[r['pcm_key']]for r in rs])[:320000];qs={r['family']:[ids(q)for q in r['qs']]for r in rs if r['intent']};Q=[list(q)for k,v in sorted(qs.items())for q in v];results=[]
 for i in range(4):
  t=time.process_time();w=time.perf_counter()
  with torch.no_grad():lp=log_softmax(m(torch.tensor((extract(pcm)-mu)/sd)[None])[0],dim=-1).numpy()
  ends=np.arange(8,len(lp)+1,4);t0=time.process_time();w0=time.perf_counter();D=[evaluate(lp,q,ends)for q in Q];r=np.stack([v['raw']for v in D],1);j=np.stack([v['raw_bin']for v in D],1);t1=time.process_time();w1=time.perf_counter();free,fa,ph,n=score_bank(lp,ends,Q,r,j);t2=time.process_time();w2=time.perf_counter();sp=[]
  for th in (.1,.15,.2):
   ts=time.process_time();ws=time.perf_counter();_,f0,p0,n0=sparse_score_bank(lp,ends,Q,r,j,np.log(th));sp.extend([time.process_time()-ts,time.perf_counter()-ws,n0]);act=ph.max(1)>=np.log(th)
   if not np.array_equal(act,p0.max(1)>=np.log(th))or not np.array_equal(ph[act].argmax(1),p0[act].argmax(1)):raise ValueError('callback equivalence')
  if i:results.append([t0-t,w0-w,t1-t0,w1-w0,t2-t1,w2-w1]+sp)
 v=np.median(results,axis=0);v0=v[:6]*1000/(len(pcm)/16000);sparse={str(th):{'cpu_ms_per_s':float(v[6+3*i]*1000/(len(pcm)/16000)),'wall_ms_per_s':float(v[7+3*i]*1000/(len(pcm)/16000)),'shared_partitions':int(v[8+3*i])}for i,th in enumerate((.1,.15,.2))}
 (P/(arm+'-host-aggregate.json')).write_text(json.dumps(dict(scope='x86 Python NumPy Torch, 20s same prefix, one thread, all duration rerank overhead included in raw computation, 3 repetitions, not ARM',queries=len(Q),seconds=len(pcm)/16000,columns=['encoder_cpu_ms_per_s','encoder_wall_ms_per_s','raw_and_rerank_cpu_ms_per_s','raw_and_rerank_wall_ms_per_s','free_partition_cpu_ms_per_s','free_partition_wall_ms_per_s'],median=v0.tolist(),full_shared_partitions=n,sparse=sparse,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2)+'\n');print(v0.tolist(),sparse)
if __name__=='__main__':main()
