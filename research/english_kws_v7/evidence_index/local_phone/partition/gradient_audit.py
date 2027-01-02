"""Frozen TRAIN-only matched windows: compare negative-loss slope saturation.
No weight updates. Scores on each model's actual selected endpoint, same physical windows."""
from mine_all import *
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);before=[sha(P/f)for f in ('feature-receipt.json','schedule.json')]
 F,T,G,w,S,_=prepare();after=[sha(P/f)for f in ('feature-receipt.json','schedule.json')]
 if before!=after:raise ValueError('replay drift')
 L=lexical(G);out={}
 for arm in ('baseline',)+ARMS:
  m,mu,sd,b=base_model()
  if arm!='baseline':
   fp=P/(arm+'-model.pt');f=J(P/(arm+'-fit.json'))
   if sha(fp)!=f['sha']or f['base']!=b:raise ValueError('fit')
   m.load_state_dict(torch.load(fp,weights_only=True))
  m.eval();count=collections.Counter();vals=collections.defaultdict(list)
  for batch in S[::24]:
   keys=[(p,c,i)for p,c in batch for i in (0,1)];N=max(len(F[k])for k in keys);x=np.zeros((len(keys),N,40),np.float32)
   for j,k in enumerate(keys):x[j,:len(F[k])]=F[k]
   with torch.no_grad():
    lp=log_softmax(m(torch.tensor(x)),dim=-1);rec,c=choose(lp,keys,G,L,F,True);count.update(c);raw,score=scores(lp,rec,True)
    for v,s,r in zip(raw.tolist(),score.tolist(),rec):
     if r[4]:vals['pos_raw'].append(v);vals['pos_cond'].append(s)
     else:
      vals['neg_raw'].append(v);vals['neg_cond'].append(s)
      vals['neg_slope_raw'].append(float(torch.sigmoid(torch.tensor(6*(v-math.log(.12))))));vals['neg_slope_cond'].append(float(torch.sigmoid(torch.tensor(6*(s-math.log(.12))))))
   count['forwards']+=len(keys)
  out[arm]=dict(counts=count,summary={k:dict(n=len(v),median=float(np.median(v)),p95=float(np.percentile(v,95)),mean=float(np.mean(v)),below_1e_3=int(sum(x<.001 for x in v)) if 'slope'in k else None) for k,v in vals.items()})
  print(arm,out[arm],flush=True)
 (P/'gradient-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
