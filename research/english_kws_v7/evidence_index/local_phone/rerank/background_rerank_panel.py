"""Exact same frozen train panel replay, all-label conditional partition only.
No duration reranking, no new fit, no use of CHECK."""
from pathlib import Path
import sys,collections,json,numpy as np,torch,time
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1356_ownership';B=R/'v1352_local_phone'
sys.path[:0]=[str(V),str(R/'v1347_reciprocal')]
from mine import prior_model,J,sha,H,Local
from train_data import open_audio,extract
from torch.nn.functional import log_softmax
from background import rerank_bank
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(B/'manifest.json');A=open_audio(d);sel=J(P/'selection.json');T=J(P/'panel-receipt.json');Z=np.load(P/'trace.npz');oldbg=np.load(P/'background-trace.npz')
 if sha(P/'selection.json')!=T['selection_sha']or sel['source_manifest']!=sha(B/'manifest.json')or sha(P/'trace.npz')!=T['trace_sha']:raise ValueError('panel')
 G=collections.defaultdict(dict)
 for r in d['rows']:
  if r['split']=='TRAIN':G[r['pair']][r['condition'],r['role']]=r
 _,mu,sd,b=prior_model();fp=V/'hard_compete-model.pt';fit=J(V/'hard_compete-fit.json')
 if sha(fp)!=fit['sha']or fit['sha']!=T['model_sha']or fit['base']!=b:raise ValueError('fit')
 m=Local(64).eval();m.load_state_dict(torch.load(fp,weights_only=True));out={};actual=0;calls=0;stats={}
 for k,s in T['groups'].items():
  name,root,co=k.split('|');ps=sel['panels'][name];rr=[(p,G[p['pairs'][root]][co,i])for p in ps for i in (0,1)];rng=np.random.default_rng(135701);rr=[rr[i]for i in rng.permutation(len(rr))];parts=[]
  for p,r in rr:
   y=A[r['pcm_source']][r['pcm_key']]
   if H(y)!=r['pcm_sha']:raise ValueError('row')
   parts.extend([y,np.zeros(3200,np.int16)])
  pcm=np.concatenate(parts)
  if H(pcm)!=s['pcm_sha']:raise ValueError('stream')
  with torch.no_grad():lp=log_softmax(m(torch.tensor((extract(pcm)-mu)/sd)[None])[0],dim=-1).numpy()
  actual+=1;ends=Z[k+'|ends'];raw=Z[k+'|raw'];bins=Z[k+'|raw_bin'];t=time.process_time()
  f,a,j,n=rerank_bank(lp,ends,s['queries']);calls+=n;cpu=time.process_time()-t
  if np.max(np.abs(f-oldbg[k+'|bg_phone']))>1e-8:raise ValueError('first parity')
  for mode,v in [('bg_first',f),('bg_rerank',a),('bg_bin',j)]:out[k+'|'+mode]=v
  stats[k]=dict(shared_free_partitions=n,query_windows=int((raw>-1e5).sum()),cpu_s=cpu)
  print(k,n,round(cpu,2),flush=True)
 fp=P/'background-rerank-trace.npz';np.savez_compressed(fp,**out);(P/'background-rerank-receipt.json').write_text(json.dumps(dict(scope='same physical winner, uniform all-label same U,T partition; no new calibration, no true background speech model',actual_forwards=actual,shared_partitions=calls,trace_sha=sha(fp),base_trace=sha(P/'trace.npz'),stats=stats),indent=2)+'\n')
if __name__=='__main__':main()
