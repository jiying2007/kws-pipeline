"""Same data/schedule, warm dense frame CE versus CE+complete sentence CTC. No CHECK training."""
from pathlib import Path
import json,collections,time,copy,re,numpy as np,torch
from torch.nn.functional import log_softmax,ctc_loss
from train_margin import prepare,load_init,J,sha,H,extract,ids,targets
P=Path(__file__).resolve().parent
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1)
 base,mu,sd,_=load_init();F,T,G,M,w,_,PCM=prepare();ad=J(P/'private-admission.json')
 # historical and distinct new train groups; each entry is pair, conditions, roles
 old=collections.defaultdict(list);receipt=J(P/'feature-receipt.json')
 for r in receipt['rows']:
  import ast
  p,c,i=ast.literal_eval(r['key'])
  if c=='clean'and i==0:old[r['root']].append(p)
 roots=('piper','kitten','flite');fresh=collections.defaultdict(list);full={};meta=[];mass=np.zeros(40)
 for root in roots:
  d=J(P/root/'check-manifest.json');a=P/root/'check-audio.npz';assert sha(a)==d['audio_sha'];z=np.load(a);ok={r['pair']for r in ad if r['root']==root and r['split']=='TRAIN'and r['qualified']}
  obs={v['key']:v for v in J(P/root/'observer-receipt.json')['rows']}
  for r in d['rows']:
   if r['split']!='TRAIN' or r['pair']not in ok:continue
   y=z[r['pcm_key']];assert H(y)==r['pcm_sha'];p=('v1373_'+root,r['pair']);k=(p,r['condition'],r['role']);x=(extract(y)-mu)/sd;Y,V=targets(r,len(x));F[k]=x;T[k]=(Y,V);mass+=Y.sum(0)
   q=ids(r['qs'][r['role']]);pre=ids(('M EH1 N SH AH0 N' if r['carrier']==0 else 'S P IY1 K').split());post=ids(('W AH1 N S' if r['carrier']==0 else 'T AH0 D EY1').split());expected=pre+q+post
   # full expected text path only used when complete exact native phone list agrees
   actual=tuple(int(v[2])for v in r['marks']);f=expected if actual==expected else None
   if root=='flite':
    # Prospective TRAIN-only carrier schwa alternate: CMU AH0, Flite AX. Never relabel body or eval.
    clean=r['pcm_key'].replace('|white5|','|clean|');decoded=obs[clean]['decoded'];same=re.findall('[a-z]+',decoded.lower())==re.findall('[a-z]+',r['input_text'].lower())
    seg=[(sym.upper(),word)for _,_,sym,word in r['segment_receipt']if word is not None]
    from train_margin import ids as phids
    phones=[('AH'if sym=='AX'and word in ('mention','today')else sym)for sym,word in seg]
    try: mapped=phids(phones)
    except ValueError:mapped=None
    if same and mapped==expected:f=expected
   if r['condition']=='clean':
    full[p,r['role']]=f
    if r['role']==0:fresh[root].append(p)
   meta.append(dict(key=str(k),pcm_sha=H(y),feature_sha=H(x),target_sha=H(Y),valid=int(V.sum()),ctc=bool(f),root=root))
 assert all(fresh[r] for r in roots)
 # Historical full text paths are nominal, not necessarily exact native paths; do not apply CTC to them.
 # Schedule uses each admitted fresh pair at least once, with equal actual root draw counts.
 rng=np.random.default_rng(1373);S=[];counts=collections.Counter();od={r:list(old[r])for r in old};nd={r:list(fresh[r])for r in roots}
 for v in (*od.values(),*nd.values()):rng.shuffle(v)
 for step in range(384):
  pairs=[]
  for rt in ('piper','kitten'):
   pairs.append(od[rt][step%len(od[rt])]);counts['old_'+rt]+=1
  for rt in roots:
   pairs.append(nd[rt][step%len(nd[rt])]);counts['new_'+rt]+=1
  S.append(pairs)
 assert all(set(v).issubset({p for b in S for p in b})for v in nd.values())
 (P/'ax-feature-receipt.json').write_text(json.dumps(meta,separators=(',',':'))+'\n');(P/'ax-schedule.json').write_text(json.dumps(S,separators=(',',':'))+'\n')
 print('admitted', {k:len(v) for k,v in fresh.items()},'new frames',len(meta),'CTC exact',sum(r['ctc']for r in meta), 'draws',dict(counts),flush=True)
 for arm in ('sequence_ax',):
  torch.manual_seed(1373);m=copy.deepcopy(base.trunk);opt=torch.optim.AdamW(m.parameters(),lr=.0007);t=time.monotonic();stats=collections.Counter();losses=[]
  for i,b in enumerate(S):
   # matched clean and noisy views for every pair and role
   keys=[(p,c,r)for p in b for c in ('clean','white5')for r in (0,1)];N=max(len(F[k])for k in keys);x=np.zeros((len(keys),N,40),np.float32);y=np.zeros_like(x);v=np.zeros((len(keys),N),bool);lengths=[];ctc=[];ix=[];nl=[]
   for j,k in enumerate(keys):
    n=len(F[k]);x[j,:n]=F[k];y[j,:n],v[j,:n]=T[k];lengths.append(n);q=full.get((k[0],k[2]))
    if q is not None:ctc.extend(q);ix.append(j);nl.append(len(q))
   z=log_softmax(m(torch.tensor(x)),-1);Y=torch.tensor(y)*w;V=torch.tensor(v);ce=-(z*Y).sum(-1)[V].sum()/Y.sum(-1)[V].sum()
   aux=ctc_loss(z[ix].transpose(0,1),torch.tensor(ctc),torch.tensor([lengths[j]for j in ix]),torch.tensor(nl),blank=39,reduction='mean',zero_infinity=False)if ix else ce*0
   loss=ce+(.2*aux if arm=='sequence_ax'else 0);assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
   stats['presentations']+=len(keys);stats['ctc_exact_terms']+=len(ix);stats['valid_frames']+=int(V.sum());losses.append([float(ce.detach()),float(aux.detach())])
   if (i+1)%96==0:print(arm,i+1,np.mean(losses[-32:],0).tolist(),round(time.monotonic()-t,1),flush=True)
  f=P/(arm+'-model.pt');torch.save(m.state_dict(),f);(P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(f),base='8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b',params=sum(x.numel()for x in m.parameters()),counts=stats,updates=len(S),draws=counts,admitted={k:len(v)for k,v in fresh.items()},schedule_sha=sha(P/'ax-schedule.json'),features_sha=sha(P/'ax-feature-receipt.json'),last32=np.mean(losses[-32:],0).tolist(),seconds=time.monotonic()-t),indent=2)+'\n')
if __name__=='__main__':main()
