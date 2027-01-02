"""Observed max-min paths at fixed callbacks; path tie convention is not phonetic alignment."""
from pathlib import Path
import sys,json,collections,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1360_adaptive'))
from mine_all import base_model,J,sha,H,ids
from train_data import extract
sys.path.insert(0,str(P))
from bottleneck import Evidence,MIN_D,MAX_D,numpy_path
sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks
def path(e,q,end):
 # Exact score and deterministic earliest duration tie, only past frames.
 x=np.asarray(e[:end],float)[:,list(q)].T;u,T=x.shape;c=np.concatenate([np.zeros((u,1)),np.cumsum(x,axis=1)],1);d=np.arange(MIN_D,MAX_D+1);tt=np.arange(T+1);st=tt[:,None]-d;ok=st>=0;st=st.clip(0);seg=(c[:,:,None]-c[:,st])/d;seg=np.where(ok[None],seg,-1e4);prev=np.full(T+1,1e4);back=[]
 for j in range(u):
  z=np.minimum(prev[st],seg[j]);jj=z.argmax(1);back.append(jj);prev=z[np.arange(T+1),jj]
 score=prev[T];dr=[];parts=[];k=T
 for j in range(u-1,-1,-1):
  a=int(back[j][k]);n=int(d[a]);dr.append(n);parts.append(float(seg[j,k,a]));k-=n
 if k<0:raise ValueError('invalid path')
 return score,k,list(reversed(dr)),list(reversed(parts))
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);base,mu,sd,b=base_model();arm=sys.argv[1];m=Evidence(base);f=J(P/(arm+'-fit.json'));fp=P/(arm+'-model.pt');assert sha(fp)==f['sha'];m.load_state_dict(torch.load(fp,weights_only=True));m.eval();D=J(P/'check/check-manifest.json');Z=np.load(P/'check/check-audio.npz');r=J(P/(arm+'-receipt.json'));S=np.load(P/(arm+'-trace.npz'));qs={x['family']:[ids(q)for q in x['qs']]for x in D['rows']};records=[];par=0.
 for k,v in r['streams'].items():
  root,voice,carrier,co=k.split('|');rr=[x for x in D['rows']if (x['root'],x['voice'],x['carrier'],x['condition'])==(root,int(voice),int(carrier),co)];rng=np.random.default_rng(136200);rr=[rr[i]for i in rng.permutation(len(rr))];pcm=np.concatenate([p for x in rr for p in (Z[x['pcm_key']],np.zeros(3200,np.int16))]);assert H(pcm)==v['pcm_sha']
  with torch.no_grad():_,e=m(torch.tensor((extract(pcm)-mu)/sd)[None]);e=e[0].numpy().astype(float)
  ends=S[k+'|ends'];scores=S[k+'|seq'];seen=set()
  for q,t in callbacks(scores,ends,v['keys'],0.):
   i=[j for j,(a,s,b)in enumerate(v['intents'])if a==q and b<=t<=b+8000];kind='other'
   if i:
    kind='duplicate'if i[0]in seen else 'matched';seen.add(i[0])
   elif any(a==q and s<=t<b for a,s,b in v['intents']):kind='early'
   elif any(a^1==q and s<=t<=b+8000 for a,s,b in v['intents']):kind='sibling'
   u=qs[q//2][q%2];score,start,ds,part=path(e,u,t//160);j=int(np.where(ends==t//160)[0][0]);par=max(par,abs(score-scores[j,v['keys'].index(q)]));assert par<1e-8
   records.append(dict(kind=kind,root=root,condition=co,score=score,length=len(u),durations=ds,start=start,end=t//160,limiting=int(np.argmin(part)),parts=part))
 out=collections.defaultdict(list)
 for x in records:out[x['kind']].append(x)
 agg={}
 for k,v in out.items():
  n=np.array([sum(x['durations'])for x in v]);a=[d for x in v for d in x['durations']];agg[k]=dict(callbacks=len(v),median_total_ms=float(np.median(n)*10),minimum_duration_segments=sum(d==MIN_D for d in a),segments=len(a),median_score=float(np.median([x['score']for x in v])),any_min_duration=sum(MIN_D in x['durations']for x in v),limiting_min_duration=sum(x['durations'][x['limiting']]==MIN_D for x in v))
 (P/(arm+'-path-aggregate.json')).write_text(json.dumps(dict(scope='actual fixed 0 logit callbacks max-min path, deterministic shorter-duration tie; not true phoneme duration, no fitting',max_score_parity=par,groups=agg),indent=2)+'\n')
 print(arm,agg)
if __name__=='__main__':main()
