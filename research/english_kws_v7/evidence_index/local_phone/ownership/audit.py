"""Frozen TRAIN-only same-window occupancy and deletion competition audit.
No training or evaluation on CHECK; query selection based on expected phone paths."""
from pathlib import Path
import sys,json,collections,hashlib,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1352_local_phone';V=R/'v1355_segmental'
sys.path[:0]=[str(V),str(R/'v1347_reciprocal')]
from train import load_warm,open_audio,ids,contains,C,sha,H,Local,extract,J
from torch.nn.functional import log_softmax
from ownership import diagnostics,stream_grid
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(B/'manifest.json');A=open_audio(d)
 if set(A)!=set(d['sources']):raise ValueError('archives')
 old=J(R/'v1350_query_coverage/manifest.json');ca={(r['pair'],r['role']):r['carrier']for r in old['rows']if r['condition']=='clean'and r['split']=='TRAIN'}
 G=collections.defaultdict(dict);Q=collections.defaultdict(set)
 for r in d['rows']:
  if r['split']!='TRAIN':continue
  G[r['pair']][r['condition'],r['role']]=r
  for q in r['qs']:Q[len(q)].add(ids(q))
 Q={k:sorted(v)for k,v in Q.items()};rng=np.random.default_rng(1356);chosen=[]
 for root in ('piper','kitten'):
  for name,fn in [('short',lambda n:n==3),('medium',lambda n:n==4),('long',lambda n:n>=5)]:
   pp=[p for p,g in sorted(G.items())if g['clean',0]['root']==root and fn(len(g['clean',0]['qs'][0]))]
   selected=rng.choice(pp,12,replace=False);chosen.extend(int(p)for p in selected)
 (P/'selection.json').write_text(json.dumps(dict(scope='train-only paired root/length stratified, 12 pairs per stratum',pairs=chosen,seed=1356),separators=(',',':'))+'\n')
 base,mu,sd,b=load_warm();fit=J(V/'open-fit.json');f=V/'open-model.pt'
 if sha(f)!=fit['sha']or fit['base']!=b:raise ValueError('fit')
 m=Local(64).eval();m.load_state_dict(torch.load(f,weights_only=True));ms={'warm_dense':base.eval(),'open':m};fits={'warm_dense':b,'open':fit['sha']}
 rows=[];forwards=0;query_scores=0;maxpar=0.;unsupported=collections.Counter()
 for p in chosen:
  for co in ('clean','white5'):
   for role in (0,1):
    r=G[p][co,role];y=A[r['pcm_source']][r['pcm_key']]
    if H(y)!=r['pcm_sha']:raise ValueError('PCM')
    x=(extract(y)-mu)/sd;ends=np.arange(8,len(x)+1,4);q=ids(r['qs'][role]);fo=ids(r['qs'][1-role]);car=ca[r['original_pair'],role];_,pp,_,po=C['TRAIN'][car];pre=ids(pp.replace('|',' ').split());post=ids(po.split());expected=pre+q+post
    # Two same-length and two 3-phone absent strings (duplicates removed).
    absent={}
    for n in (len(q),3):
     cand=[v for v in Q[n]if v not in (q,fo)and not contains(expected,v)]
     if len(cand)<2:raise ValueError('absent pool')
     rr=np.random.default_rng(np.random.SeedSequence([1356,p,role,n]));pick=rr.choice(len(cand),2,replace=False)
     absent.update({cand[i]:'absent_short'if n==3 else'absent_matched_length'for i in pick})
    a,bod=[float(v+r['mark_offset'])for v in r['span']];pv=(ends*160>=bod)&(ends*160<=bod+8000);pre_v=ends*160<=a-1280
    for arm,model in ms.items():
     with torch.no_grad():lp=log_softmax(model(torch.tensor(x)[None])[0],dim=-1).numpy().astype(np.float64)
     forwards+=1;gr={w:stream_grid(lp,list(w),ends)for w in [q,fo,*absent]}
     query_scores+=sum(arr.size for arr in gr.values())
     def peak(w,valid,tag):
      nonlocal maxpar
      z=gr[w];v=z.copy();v[~valid]=-1e6
      i,j=np.unravel_index(np.argmax(v),v.shape)
      if v[i,j]<=-1e5:unsupported[tag]+=1;return None
      end=int(ends[i]);n=(4,6,8,10)[j]*len(w);r0=diagnostics(lp[end-n:end],list(w));delta=abs(r0['score']-v[i,j]);maxpar=max(maxpar,delta)
      if delta>1e-9:raise ValueError(('DP parity',delta))
      rec=dict(pair=p,role=role,root=r['root'],condition=co,arm=arm,tag=tag,q=list(w),true_q=list(q),pcm_sha=r['pcm_sha'],end=end,frames=n,duration_bin=(4,6,8,10)[j],query_length=len(w),native_start=a,native_end=bod,**r0);rows.append(rec);return i
     pi=peak(q,pv,'positive')
     if not contains(pre,q):peak(q,pre_v,'prebody')
     if not contains(expected,fo):peak(fo,np.ones(len(ends),bool),'foil')
     for w,tag in absent.items():
      peak(w,np.ones(len(ends),bool),tag)
      if pi is not None:
       v=np.zeros(len(ends),bool);v[pi]=1;peak(w,v,tag+'_same_end')
 out=dict(scope='TRAIN only, frozen peak diagnostic; expected lexical absence not independent human phonetic truth; no minimum-duration or threshold fitting',fits=fits,source_manifest=sha(B/'manifest.json'),selection_sha=sha(P/'selection.json'),forwards=forwards,query_mode_scores=query_scores,max_score_parity=maxpar,unsupported=unsupported,rows=rows);(P/'audit-receipt.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(forwards,query_scores,len(rows),maxpar,dict(unsupported),flush=True)
if __name__=='__main__':main()
