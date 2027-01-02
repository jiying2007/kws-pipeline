"""Matched-budget new sequence model; TRAIN-only lexical queries and waveforms."""
from pathlib import Path
import sys,json,collections,math,time,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1360_adaptive'))
from mine_all import base_model,J,sha,H,ids
from train_data import extract,targets,open_audio,C,contains
sys.path.insert(0,str(P))
from bottleneck import Evidence,torch_path,MAX_D
from torch.nn import functional as F
OLD=R/'v1352_local_phone';A0=R/'v1350_query_coverage'
NEW_C=[('S EY1','T W AY1 S'),('P R AH0 N AW1 N S','JH EH1 N T L IY0')]
def prepare():
 base,mu,sd,b=base_model();old=J(OLD/'manifest.json');A=open_audio(old);assert set(A)==set(old['sources']);oldc={(r['pair'],r['role']):r['carrier']for r in J(A0/'manifest.json')['rows']if r['split']=='TRAIN' and r['condition']=='clean'}
 new=J(P/'train/check-manifest.json');nf=P/'train/check-audio.npz';assert sha(nf)==new['audio_sha'];Z=np.load(nf)
 D={};F0={};T={};G={};receipt=[];mass=np.zeros(40);groups=collections.defaultdict(list);nqual=collections.defaultdict(dict)
 for r in new['rows']:
  assert r['split']=='TRAIN'
  if r['condition']=='clean':nqual[r['pair']][r['role']]=bool(r['qualified'])
 accepted={p for p,v in nqual.items()if len(v)==2 and all(v.values())}
 for source,rows in [('old',old['rows']),('crossed',new['rows'])]:
  for r in rows:
   if r['split']!='TRAIN' or (source=='crossed'and r['pair']not in accepted):continue
   if not r['qualified']:raise ValueError('train qualification')
   if source=='old':
    y=A[r['pcm_source']][r['pcm_key']];_,pre,_,post=C['TRAIN'][oldc[r['original_pair'],r['role']]]
   else:y=Z[r['pcm_key']];pre,post=NEW_C[r['carrier']]
   assert H(y)==r['pcm_sha']
   p=(source,r['pair']);k=(p,r['condition'],r['role']);x=(extract(y)-mu)/sd;Y,V=targets(r,len(x));F0[k]=x;T[k]=(Y,V);D[k]=r;mass+=Y.sum(0)
   q=ids(r['qs'][r['role']]);foil=ids(r['qs'][1-r['role']]);pre=ids(pre.replace('|',' ').split());post=ids(post.split());full=pre+q+post
   if r['condition']=='clean':
    G[p,r['role']]=dict(q=q,foil=foil,full=full,pre_clear=not contains(pre,q),post_clear=not contains(post,q),start=int(round(r['span'][0]+r['mark_offset'])),end=int(round(r['span'][1]+r['mark_offset'])))
    if r['role']==0:groups[source,r['root']].append(p)
   receipt.append(dict(key=str(k),pcm_sha=H(y),feature_sha=H(x),target_sha=H(Y),valid_frames=int(V.sum())))
 bank=sorted({g['q']for g in G.values()});assert len(bank)>100
 for k,g in G.items():
  pool=[x for x in bank if len(x)==len(g['q']) and x!=g['foil'] and not contains(g['full'],x)];assert pool
  g['absent']=pool;g['foil_clear']=not contains(g['full'],g['foil'])
 rng=np.random.default_rng(1363);orders={k:[v[i]for i in rng.permutation(len(v))]for k,v in groups.items()};used=collections.Counter();schedule=[]
 for step in range(576):
  a=[]
  for source,root in [('old','piper'),('old','kitten'),('old','piper'),('old','kitten'),('crossed','piper'),('crossed','kitten')]:
   k=source,root;p=orders[k][used[k]%len(orders[k])];used[k]+=1;co=('clean','white5')[int(rng.random()<.65)];a.append((p,co))
  schedule.append(a)
 w=np.clip(np.sqrt(np.median(mass[:39])/mass),.35,3.).astype(np.float32)
 (P/'long-feature-receipt.json').write_text(json.dumps(dict(base=b,old_manifest=sha(OLD/'manifest.json'),new_manifest=sha(P/'train/check-manifest.json'),class_weights=w.tolist(),groups={str(k):len(v)for k,v in groups.items()},crossed_accepted=len(accepted),crossed_total=len(nqual),query_bank=len(bank),rows=receipt),separators=(',',':'))+'\n')
 (P/'long-schedule.json').write_text(json.dumps(schedule,separators=(',',':'))+'\n')
 print('prepared',len(D),'crossed',len(accepted),'/',len(nqual),'dictionary',len(bank),'groups',{str(k):len(v)for k,v in groups.items()},flush=True)
 return F0,T,G,w,schedule,b
def query_plan(keys,G,F0,step):
 # Keep same negative count and plan per matched arm. Full lexical path exclusions.
 rows=[]
 for j,k in enumerate(keys):
  p,c,i=k;g=G[p,i];q=g['q'];n=len(F0[k]);ends=(np.arange(n)+1)*160
  pos=(ends>=g['end'])&(ends<=g['end']+2560)
  if pos.any():rows.append((j,q,pos,True,'positive'))
  if g['foil_clear']:rows.append((j,g['foil'],np.ones(n,bool),False,'foil'))
  pool=g['absent'];rng=np.random.default_rng(np.random.SeedSequence([1362,step,j]))
  for w in [pool[z]for z in rng.choice(len(pool),min(2,len(pool)),replace=False)]:rows.append((j,w,np.ones(n,bool),False,'absent'))
  # Strictly before nominal completion minus 80ms, only if prefix cannot contain query.
  early=(ends<=g['end']-1280)
  if g['pre_clear'] and early.any():rows.append((j,q,early,False,'early'))
  # Guarantee even longest candidate path starts beyond nominal body and guard.
  post=(ends>=g['end']+1280+MAX_D*len(q)*160)
  if g['post_clear'] and post.any():rows.append((j,q,post,False,'post'))
 return rows
def path_loss(e,rows,N):
 K=max(len(r[1])for r in rows);q=np.zeros((len(rows),K),np.int64);u=[];bb=[];mask=np.zeros((len(rows),N),bool);y=[]
 for i,(j,w,v,p,_) in enumerate(rows):q[i,:len(w)]=w;u.append(len(w));bb.append(j);mask[i,:len(v)]=v;y.append(p)
 score=torch_path(e[torch.tensor(bb)],torch.tensor(q),torch.tensor(u));value=score.masked_fill(~torch.tensor(mask),-1e4).amax(1);y=torch.tensor(y);ok=value>-1e3
 if not (ok&y).any() or not (ok&~y).any():raise ValueError('event geometry')
 # Positive and absent episodes equally weighted, exact bottleneck score logit.
 a=F.softplus(1-value[ok&y]).mean();b=F.softplus(1+value[ok&~y]).mean()
 return (a+b)/2,a,b,int((ok&y).sum()),int((ok&~y).sum()),float(value[ok&y].detach().mean()),float(value[ok&~y].detach().mean())
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);F0,T,G,w,S,b=prepare();w=torch.tensor(w)
 for old_arm in ('dense','sequence'):
  arm=old_arm+'_long'
  torch.manual_seed(1362);m=Evidence(base_model()[0]);prev=P/(old_arm+'-model.pt');pf=J(P/(old_arm+'-fit.json'));assert sha(prev)==pf['sha'] and pf['base']==b;m.load_state_dict(torch.load(prev,weights_only=True));opt=torch.optim.AdamW(m.parameters(),lr=.0006);start=time.monotonic();stats=collections.Counter();losses=[]
  for step,batch in enumerate(S):
   keys=[(p,c,i)for p,c in batch for i in (0,1)];N=max(len(F0[k])for k in keys);x=np.zeros((len(keys),N,40),np.float32);y=np.zeros_like(x);valid=np.zeros((len(keys),N),bool)
   for j,k in enumerate(keys):
    n=len(F0[k]);x[j,:n]=F0[k];y[j,:n],valid[j,:n]=T[k]
   lp,e=m(torch.tensor(x));Y=torch.tensor(y);V=torch.tensor(valid);weighted=Y*w;ce=-(lp*weighted).sum(-1)[V].sum()/weighted.sum(-1)[V].sum()
   # Independent evidence logits, positive mass vs all other phones. No label for unowned frames.
   bce=F.binary_cross_entropy_with_logits(e[V],Y[:,:,:39][V],reduction='none');pos=Y[:,:,:39][V];frame=(bce*(1+7*pos)).mean()
   rows=query_plan(keys,G,F0,step+192)
   if old_arm=='sequence':event,a,n,pn,nn,ps,ns=path_loss(e,rows,N)
   else:event=ce*0;a=event;n=event;pn=nn=0;ps=ns=0.
   loss=ce+.5*frame+(.75*event if old_arm=='sequence' else 0)
   if not torch.isfinite(loss):raise ValueError('loss')
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
   stats['examples']+=len(keys);stats['valid_frames']+=int(V.sum());stats['positive_episodes']+=pn;stats['negative_episodes']+=nn;stats.update('plan_'+r[-1]for r in rows);stats.update('samples_'+p[0]for p,c,i in keys)
   losses.append([float(t.detach())for t in (ce,frame,event,a,n)]+[ps,ns])
   if (step+1)%24==0:print(arm,step+1,np.mean(losses[-24:],axis=0).tolist(),round(time.monotonic()-start,1),flush=True)
  f=P/(arm+'-model.pt');torch.save(m.state_dict(),f);(P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(f),base=b,resume=pf['sha'],total_updates=len(S)+pf['updates'],params=sum(v.numel()for v in m.parameters()),updates=len(S),counts=stats,schedule_sha=sha(P/'long-schedule.json'),feature_sha=sha(P/'long-feature-receipt.json'),last24=np.mean(losses[-24:],axis=0).tolist(),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
