"""Train only on verified V1375 TRAIN + exact V1373 TRAIN replay; fresh V1376 held data never read."""
import sys,time,copy,collections,json,ast,numpy as np,torch
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1373_factorial';V=R/'v1375_context';sys.path[:0]=[str(B),str(R/'v1374_ctc')]
from train_margin import load_init,extract,targets,sha,J,H,ids,contains
from eval_ax import expected
from ctc_mass import released
from occurrence import label_windows,loss,release_bank
from admit_context import ref
from torch.nn.functional import log_softmax,ctc_loss
ROOTS=('piper','kitten','flite');ARMS=('control','occurrence','timing')
def full_geometry(r,n):
 pre,q,post=ref(r);full=pre+q+post;fo=ids(r['qs'][1-r['role']]);assert not contains(full,fo)
 lo=max(0,int(np.ceil((r['span'][0]+r['mark_offset']+640)/160))-1);hi=min(n,int(np.ceil((r['span'][1]+r['mark_offset']+640)/160))-1)
 assert hi>lo
 w=release_bank(n,len(q));pos,dis,near=label_windows(w,lo,hi,4)
 # Ensure the exact q occurs only at the body in the canonical full path.
 hit=[j for j in range(len(full)-len(q)+1)if full[j:j+len(q)]==q];assert hit==[len(pre)]
 # Only pre-body disjoint negatives, because causal post-body logits may retain history.
 safe=dis&(w[:,0]+w[:,1]<=lo-4)
 # earliest complete, and one fully-contained late window if different; never label it absent
 chosen=np.flatnonzero(pos);rows=[]
 if len(chosen):
  idx=int(chosen[0]);s,L=map(int,w[idx]);rows.append((s,L,q,True,'contained',lo,hi))
  rows.append((s,L,fo,False,'wrong_same_window',lo,hi))
  late=np.flatnonzero(pos&~near)
  if len(late)and late[-1]!=idx:
   s,L=map(int,w[late[-1]]);rows.append((s,L,q,True,'late_contained',lo,hi))
  if safe.any():
   s,L=map(int,w[np.flatnonzero(safe)[-1]]);rows.append((s,L,q,False,'pre_disjoint',lo,hi))
 return rows,dict(windows=len(w),contained=int(pos.sum()),contained_late=int((pos&~near).sum()),disjoint=int(dis.sum()),pre_absent=int(safe.sum()),ambiguous=int((~pos&~dis).sum()),lo=lo,hi=hi)
def prepare():
 m,mu,sd,_=load_init();m=m.trunk;f=B/'sequence_ax-model.pt';assert sha(f)==J(B/'sequence_ax-fit.json')['sha'];m.load_state_dict(torch.load(f,weights_only=True))
 a=J(V/'admission-aggregate.json')['train_matched'];oldreceipt={ast.literal_eval(r['key']):r for r in J(B/'ax-feature-receipt.json')};X={};T={};Q={};plans={};meta=[];geom=[];mass=np.zeros(40);old=collections.defaultdict(list);new=collections.defaultdict(list)
 for rt in ROOTS:
  for typ,root in (('new',V),('old',B)):
   d=J(root/rt/'check-manifest.json');f=root/rt/'check-audio.npz';assert sha(f)==d['audio_sha'];z=np.load(f);group=collections.defaultdict(list)
   for r in d['rows']:
    if r['split']!='TRAIN':continue
    if typ=='new':
     if r['family']not in a[rt]:continue
     group[r['pair']].append(r)
    else:
     k=(('v1373_'+rt,r['pair']),r['condition'],r['role'])
     if k in oldreceipt and oldreceipt[k]['ctc']:group[r['pair']].append(r)
   for pair,rr in group.items():
    if len(rr)!=4:continue
    assert len({(r['condition'],r['role'])for r in rr})==4
    (new if typ=='new'else old)[rt].append(pair)
    for r in rr:
     y=z[r['pcm_key']];assert H(y)==r['pcm_sha'];x=(extract(y)-mu)/sd;yy,v=targets(r,len(x));k=(rt,typ,pair,r['condition'],r['role']);X[k]=x;T[k]=(yy,v);mass+=yy.sum(0);q=sum(ref(r),())if typ=='new'else expected(r)[1];Q[k]=q
     if typ=='new':
      plan,stat=full_geometry(r,len(x));plans[k]=plan;geom.append(dict(key=str(k),root=rt,phrase_pos=r['phrase_pos'],intent=r['intent'],panel=r['panel'],template=r['pre']+'|'+r['post'],**stat,labels=[str(x)for x in plan]))
     meta.append(dict(key=str(k),pcm_sha=r['pcm_sha'],feature_sha=H(x),target_sha=H(yy),ctc_path_len=len(q),frames=int(v.sum())))
 assert all(old[rt] and new[rt]for rt in ROOTS)
 g=collections.Counter();by=collections.defaultdict(collections.Counter);template=collections.Counter()
 for r in geom:
  key=r['root']+'|'+r['phrase_pos'];by[key].update({k:r[k]for k in ('windows','contained','contained_late','disjoint','pre_absent','ambiguous')});by[key]['rows']+=1;template[r['root']+'|'+r['panel']+'|'+r['template']+'|'+str(r['intent'])]+=1
 for p in plans.values():g.update(x[4]for x in p)
 report=dict(scope='TRAIN only, verified matched lexical/full path; guard4; pre-disjoint labels only; late contained positive, no acoustic absence from off-time',old_counts={k:len(v)for k,v in old.items()},new_counts={k:len(v)for k,v in new.items()},plan_counts=g,geometry=by,template_intent_view_counts=template)
 (P/'label-aggregate.json').write_text(json.dumps(report,indent=2)+'\n');(P/'private-labels.json').write_text(json.dumps(geom,separators=(',',':'))+'\n');(P/'features.json').write_text(json.dumps(meta,separators=(',',':'))+'\n');print(report,flush=True)
 w=torch.tensor(np.clip(np.sqrt(np.median(mass[:39])/np.maximum(1,mass)),.35,3).astype(np.float32));rng=np.random.default_rng(1376)
 for v in list(old.values())+list(new.values()):rng.shuffle(v)
 eligible={rt:[p for p in new[rt] if all(plans[(rt,'new',p,c,i)]for c in ('clean','white5')for i in (0,1))]for rt in ROOTS}
 print('wide grid eligible all roles', {rt:len(v)for rt,v in eligible.items()},flush=True)
 assert all(eligible[rt]for rt in ROOTS)
 for v in eligible.values():rng.shuffle(v)
 S=[[(new[rt][i%len(new[rt])],old[rt][i%len(old[rt])],eligible[rt][i%len(eligible[rt])])for rt in ROOTS]for i in range(144)]
 (P/'schedule.json').write_text(json.dumps(S)+'\n')
 return m,X,T,Q,plans,w,S
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);m,X,T,Q,plans,w,S=prepare()
 for arm in ARMS:
  torch.manual_seed(1376);net=copy.deepcopy(m);opt=torch.optim.AdamW(net.parameters(),lr=.0003);stats=collections.Counter();hist=[];t0=time.monotonic()
  for step,b in enumerate(S):
   keys=[(rt,typ,pair,c,i)for rt,(p,o,e)in zip(ROOTS,b)for typ,pair in (('new',p),('old',o),('new',e))for c in ('clean','white5')for i in (0,1)]
   N=max(len(X[k])for k in keys);x=np.zeros((36,N,40),np.float32);y=np.zeros_like(x);v=np.zeros((36,N),bool);lengths=[];qs=[];ql=[];ev=[]
   for j,k in enumerate(keys):
    n=len(X[k]);x[j,:n]=X[k];y[j,:n],v[j,:n]=T[k];lengths.append(n);qs.extend(Q[k]);ql.append(len(Q[k]))
    if j%12==8+step%4:
     ev.extend((j,*r)for r in plans[k])
   lp=log_softmax(net(torch.tensor(x)),-1);Y=torch.tensor(y)*w;Vmask=torch.tensor(v)
   ce=torch.stack([-(lp[j:j+12]*Y[j:j+12]).sum(-1)[Vmask[j:j+12]].sum()/Y[j:j+12].sum(-1)[Vmask[j:j+12]].sum() for j in (0,12,24)]).mean()
   ct=ctc_loss(lp.transpose(0,1),torch.tensor(qs),torch.tensor(lengths),torch.tensor(ql),blank=39,reduction='mean',zero_infinity=False)
   auxiliary=lp.sum()*0;pv=nv=0.
   if ev:
    # no update for the control arm, but the same event plan is counted.
    stats.update(r[5]for r in ev);stats.update(ROOTS[r[0]//12]+'_'+r[5]for r in ev);stats['event_steps']+=1
    if arm!='control':
     M=max(r[2]for r in ev);blank=lp.new_zeros(M,40);blank[:,39]=1
     probs=torch.stack([torch.cat((lp[j,s:s+L].exp(),blank[:M-L]),0)for j,s,L,q,a,typ,lo,hi in ev])
     mask=np.zeros((len(ev),M),bool)
     for i,(j,s,L,q,a,typ,lo,hi)in enumerate(ev):mask[i,:L]=(np.arange(s,s+L)>=hi-8)&(np.arange(s,s+L)<=hi+8)
     terms=[];ps=[];ns=[]
     for ri in range(3):
      ix=[i for i,r in enumerate(ev)if r[0]//12==ri];assert ix
      a,b,c=loss(probs[ix],[ev[i][3]for i in ix],[ev[i][4]for i in ix],mask[ix] if arm=='timing'else None);terms.append(a);ps.append(b);ns.append(c)
     auxiliary=torch.stack(terms).mean();pv=torch.stack(ps).mean();nv=torch.stack(ns).mean()
   z=ce+.2*ct+(.10*auxiliary if arm!='control'else 0);assert torch.isfinite(z);opt.zero_grad();z.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True);opt.step();stats['presentations']+=len(keys);stats['frames']+=int(Vmask.sum());hist.append([float(ce.detach()),float(ct.detach()),float(auxiliary.detach()),float(pv),float(nv)])
   if (step+1)%48==0:print(arm,step+1,np.mean(hist[-32:],0).tolist(),time.monotonic()-t0,flush=True)
  f=P/(arm+'-model.pt');torch.save(net.state_dict(),f);(P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(f),base=J(B/'sequence_ax-fit.json')['sha'],parameters=sum(p.numel()for p in net.parameters()),updates=len(S),ctc_terms_per_root=12*len(S),effective_normalized_CTC_coeff_per_root=.2*len(S)/3,stats=stats,history_last32=np.mean(hist[-32:],0).tolist(),seconds=time.monotonic()-t0,schedule_sha=sha(P/'schedule.json'),features_sha=sha(P/'features.json'),labels_sha=sha(P/'private-labels.json')),indent=2)+'\n')
if __name__=='__main__':main()
