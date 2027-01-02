"""Budget-matched carrier intervention, same family/voice/root draws and root-normalized loss."""
import sys,time,copy,collections,json,numpy as np,torch
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1373_factorial';sys.path.insert(0,str(B))
from train_margin import load_init,extract,targets,sha,J,H
from admit_context import ref
from torch.nn.functional import log_softmax,ctc_loss
ROOTS=('piper','kitten','flite');ARMS=('repeat','diverse')
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);m,mu,sd,_=load_init();m=m.trunk;f=B/'sequence_ax-model.pt';assert sha(f)==J(B/'sequence_ax-fit.json')['sha'];m.load_state_dict(torch.load(f,weights_only=True));a=J(P/'admission-aggregate.json')['train_matched']
 if any(len(a.get(rt,[]))<2 for rt in ROOTS):raise ValueError(('insufficient matched families',a))
 X={};T={};Q={};meta=[];mass=np.zeros(40)
 for rt in ROOTS:
  d=J(P/rt/'check-manifest.json');f=P/rt/'check-audio.npz';assert sha(f)==d['audio_sha'];z=np.load(f)
  for r in d['rows']:
   if r['split']!='TRAIN'or r['family']not in a[rt]:continue
   y=z[r['pcm_key']];assert H(y)==r['pcm_sha'];x=(extract(y)-mu)/sd;yy,v=targets(r,len(x));key=(rt,r['family'],r['panel'],r['condition'],r['role']);X[key]=x;T[key]=(yy,v);Q[key]=sum(ref(r),());mass+=yy.sum(0);meta.append(dict(key=str(key),pcm_sha=H(y),feature_sha=H(x),target_sha=H(yy),valid=int(v.sum()),path_length=len(Q[key])))
 # Training-only pooled normalization, same class weights all arms.
 w=torch.tensor(np.clip(np.sqrt(np.median(mass[:39])/np.maximum(1,mass)),.35,3).astype(np.float32));rng=np.random.default_rng(1375)
 for rt in ROOTS:rng.shuffle(a[rt])
 S=[[a[rt][i%len(a[rt])]for rt in ROOTS]for i in range(192)]
 (P/'schedule.json').write_text(json.dumps(S)+'\n');(P/'features.json').write_text(json.dumps(meta,separators=(',',':'))+'\n')
 for arm in ARMS:
  torch.manual_seed(1375);net=copy.deepcopy(m);opt=torch.optim.AdamW(net.parameters(),lr=.0003);stats=collections.Counter();history=[];t0=time.monotonic()
  for step,b in enumerate(S):
   keys=[(rt,fam,arm,c,i)for rt,fam in zip(ROOTS,b)for c in ('clean','white5')for i in (0,1)];N=max(len(X[k])for k in keys);x=np.zeros((12,N,40),np.float32);y=np.zeros_like(x);v=np.zeros((12,N),bool);lengths=[];ql=[];qs=[]
   for j,k in enumerate(keys):
    n=len(X[k]);x[j,:n]=X[k];y[j,:n],v[j,:n]=T[k];lengths.append(n);ql.append(len(Q[k]));qs.extend(Q[k])
   lp=log_softmax(net(torch.tensor(x)),-1);Y=torch.tensor(y)*w;V=torch.tensor(v)
   # Fixed equal root mean for both objectives, exactly four sequence examples each.
   ce=torch.stack([-(lp[j:j+4]*Y[j:j+4]).sum(-1)[V[j:j+4]].sum()/Y[j:j+4].sum(-1)[V[j:j+4]].sum() for j in (0,4,8)]).mean()
   ct=ctc_loss(lp.transpose(0,1),torch.tensor(qs),torch.tensor(lengths),torch.tensor(ql),blank=39,reduction='mean',zero_infinity=False)
   loss=ce+.2*ct;assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True);opt.step()
   stats['presentations']+=len(keys);stats['frames']+=int(V.sum());history.append([float(ce.detach()),float(ct.detach())])
   if (step+1)%48==0:print(arm,step+1,np.mean(history[-32:],0).tolist(),time.monotonic()-t0,flush=True)
  f=P/(arm+'-model.pt');torch.save(net.state_dict(),f);(P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(f),base=J(B/'sequence_ax-fit.json')['sha'],parameters=sum(p.numel()for p in net.parameters()),updates=len(S),ctc_examples_per_root=4*len(S),effective_ctc_normalized_example_coefficient_per_root=.2*len(S)/3,stats=stats,seconds=time.monotonic()-t0,loss=np.mean(history[-32:],0).tolist(),schedule_sha=sha(P/'schedule.json'),features_sha=sha(P/'features.json')),indent=2)+'\n')
if __name__=='__main__':main()
