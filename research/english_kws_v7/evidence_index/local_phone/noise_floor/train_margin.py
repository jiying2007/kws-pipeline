"""V1364 exact schedule, three matched arms from V1362 dense192.
TRAIN-only, full lexical absent bank exact hard selection in combined arm."""
from pathlib import Path
import sys,json,collections,time,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1362_sequence';A1=R/'v1364_admission';OLD=R/'v1352_local_phone';A0=R/'v1350_query_coverage'
sys.path.insert(0,str(R/'v1360_adaptive'))
from mine_all import base_model,J,sha,H,ids
from train_data import extract,targets,open_audio,C,contains
sys.path.insert(0,str(P))
from bottleneck import Evidence,torch_path,MAX_D
from normalized import NormalizedEvidence
from margin_loss import loss_for_segments
from hard_bank import mine
from torch.nn import functional as F
INIT='8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b'
SCHED='09894cfb710f4f194872a3f8df0162a7563389807b7762cb5cd9838b5bcca916'
NEW_C=[('S EY1','T W AY1 S'),('P R AH0 N AW1 N S','JH EH1 N T L IY0')]
ARMS=('raw','joint','factor')
def load_init():
 base,mu,sd,b=base_model();m=Evidence(base);f=V/'dense-model.pt';assert sha(f)==INIT and J(V/'dense-fit.json')['sha']==INIT;m.load_state_dict(torch.load(f,weights_only=True));return m,mu,sd,b
def prepare():
 _,mu,sd,b=load_init();old=J(OLD/'manifest.json');A=open_audio(old);assert set(A)==set(old['sources']);oldc={(r['pair'],r['role']):r['carrier']for r in J(A0/'manifest.json')['rows']if r['split']=='TRAIN'and r['condition']=='clean'}
 prev=J(V/'train/check-manifest.json');nf=V/'train/check-audio.npz';assert sha(nf)==prev['audio_sha'];Z=np.load(nf);prior=collections.defaultdict(dict)
 for r in prev['rows']:
  if r['condition']=='clean':prior[r['pair']][r['role']]=r['qualified']
 accept={p for p,v in prior.items()if len(v)==2 and all(v.values())};assert len(accept)==36
 pub=J(A1/'public-aggregate.json');private=J(A1/'private-pair-receipt.json');new=[r for r in private['new']if r['family']in pub['new']['complete_clean_families']];assert len(new)==24 and all(r['native']and r['observer_clean']for r in new)
 source=[]
 for r in old['rows']:
  if r['split']=='TRAIN':source.append(('old',r['pair'],r,None))
 for r in prev['rows']:
  if r['pair']in accept:source.append(('previous_crossed',r['pair'],r,Z))
 for batch in ('train','train2'):
  d=J(A1/batch/'check-manifest.json');fp=A1/batch/'check-audio.npz';assert sha(fp)==d['audio_sha'];z=np.load(fp);lookup={r['local_pair']:r for r in new if r['batch']==batch}
  for r in d['rows']:
   if r['pair']in lookup:source.append(('new_complete',lookup[r['pair']]['pair'],r,z))
 F0={};PCM={};T={};G={};M={};receipt=[];mass=np.zeros(40);groups=collections.defaultdict(set)
 for src,p,r,z in source:
  assert r['split']=='TRAIN'and r['qualified'];q=ids(r['qs'][r['role']]);foil=ids(r['qs'][1-r['role']])
  if src=='old':y=A[r['pcm_source']][r['pcm_key']];_,pre,_,post=C['TRAIN'][oldc[r['original_pair'],r['role']]]
  else:y=z[r['pcm_key']];pre,post=NEW_C[r['carrier']]
  assert H(y)==r['pcm_sha'];key=(src,p);k=(key,r['condition'],r['role']);assert k not in F0;x=(extract(y)-mu)/sd;Y,W=targets(r,len(x));F0[k]=x;PCM[k]=y;T[k]=(Y,W);mass+=Y.sum(0);pre=ids(pre.replace('|',' ').split());post=ids(post.split());full=pre+q+post
  if r['condition']=='clean':
   G[key,r['role']]=dict(q=q,foil=foil,full=full,pre_clear=not contains(pre,q),post_clear=not contains(post,q),start=int(round(r['span'][0]+r['mark_offset'])),end=int(round(r['span'][1]+r['mark_offset'])))
   if r['role']==0:groups[src,r['root']].add(key)
  pos=r['critical'];centers=(np.arange(len(x))+1)*160-640;plans=[]
  assert len(r['body_marks'])==len(q) and all(int(a[2])==q[i]for i,a in enumerate(r['body_marks'])) and q[pos]!=foil[pos]
  for i,(a,b0,pid)in enumerate(r['body_marks']):
   v=(centers>=a+r['mark_offset'])&(centers<b0+r['mark_offset'])&W&(Y[:,pid]>=.65)
   plans.append((v,int(pid),int(foil[i]),i==pos))
  M[k]=plans;receipt.append(dict(key=str(k),root=r['root'],pcm_sha=H(y),feature_sha=H(x),target_sha=H(Y),valid_frames=int(W.sum()),critical_frames=int(plans[pos][0].sum()),body_supported=int(sum(v.any()for v,*_ in plans))))
 bank=sorted({v['q']for v in G.values()});assert len(F0)==573*4
 for k,g in G.items():
  g['absent']=[x for x in bank if len(x)==len(g['q'])and x!=g['foil']and not contains(g['full'],x)];assert len(g['absent'])>=2;g['foil_clear']=not contains(g['full'],g['foil'])
 fp=A1/'candidate-schedule.json';assert sha(fp)==SCHED;S0=J(fp);S=[]
 for batch in S0:
  S.append([(tuple(p),c)for p,c,root in batch]);assert all((tuple(p),c,i)in F0 and tuple(p)in groups[p[0],root]for p,c,root in batch for i in (0,1))
 w=np.clip(np.sqrt(np.median(mass[:39])/mass),.35,3.).astype(np.float32)
 (P/'schedule.json').write_bytes(fp.read_bytes());(P/'feature-receipt.json').write_text(json.dumps(dict(base=INIT,original_base=b,groups={str(k):len(v)for k,v in groups.items()},query_bank=len(bank),weights=w.tolist(),schedule_sha=SCHED,rows=receipt),separators=(',',':'))+'\n')
 print('prepared',len(F0),'dictionary',len(bank),'groups',{str(k):len(v)for k,v in groups.items()},flush=True)
 return F0,T,G,M,torch.tensor(w),S,PCM
def event_plan(e,keys,G,F0,step):
 rows=[];cells=0;v0=[];v1=[]
 for j,k in enumerate(keys):
  p,c,i=k;g=G[p,i];n=len(F0[k]);ends=(np.arange(n)+1)*160;phase=(step+j)%4;mask=(np.arange(n)%4==phase)&(ends>=1280)
  # Positive end interval, nominal boundary only; no own incomplete-body labels.
  pos=(ends>=g['end'])&(ends<=g['end']+2560)&mask
  if pos.any():rows.append((j,g['q'],pos,True,'pos'))
  if g['foil_clear']:rows.append((j,g['foil'],mask,False,'foil'))
  chosen,cc,raw=mine(e[j,:n].detach().numpy(),g['absent'],mask,2);cells+=cc;v0.extend(raw)
  for q in chosen:rows.append((j,q,mask,False,'hard_absent'))
  pre=(ends<=g['start']-1280)&mask
  if g['pre_clear']and pre.any():rows.append((j,g['q'],pre,False,'pre'))
  post=(ends>=g['end']+1280+MAX_D*len(g['q'])*160)&mask
  if g['post_clear']and post.any():rows.append((j,g['q'],post,False,'post'))
 return rows,cells,float(np.mean(v0))
def event_loss(e,rows,N):
 K=max(len(r[1])for r in rows);q=np.zeros((len(rows),K),np.int64);u=[];bb=[];mask=np.zeros((len(rows),N),bool);y=[]
 for i,(j,w,v,p,_) in enumerate(rows):q[i,:len(w)]=w;u.append(len(w));bb.append(j);mask[i,:len(v)]=v;y.append(p)
 score=torch_path(e[torch.tensor(bb)],torch.tensor(q),torch.tensor(u));value=score.masked_fill(~torch.tensor(mask),-1e4).amax(1);y=torch.tensor(y);ok=value>-1e3
 assert (ok&y).any() and (ok&~y).any()
 a=F.softplus(1-value[ok&y]).mean();b=F.softplus(1+value[ok&~y]).mean()
 return (a+b)/2,int((ok&y).sum()),int((ok&~y).sum()),float(value[ok&y].detach().mean()),float(value[ok&~y].detach().mean())
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);F0,T,G,M,w,S=prepare()
 for arm in ARMS:
  torch.manual_seed(1366);orig=load_init()[0];m=NormalizedEvidence(orig.trunk,arm);m.load_state_dict(orig.state_dict());torch.nn.init.zeros_(m.residual.weight);torch.nn.init.zeros_(m.residual.bias);opt=torch.optim.AdamW(m.parameters(),lr=.0005)
  k0=sorted(F0)[0];x0=torch.tensor(F0[k0])[None];control=Evidence(m.trunk)
  with torch.no_grad():
   _,a0=control(x0);_,a1=m(x0)
  init_max=float((a0-a1).abs().max());assert init_max<1e-4
  init_sha=H(np.concatenate([v.detach().cpu().numpy().reshape(-1)for v in m.state_dict().values()]))
  start=time.monotonic();stats=collections.Counter();losses=[]
  for step,batch in enumerate(S):
   keys=[(p,c,i)for p,c in batch for i in (0,1)];N=max(len(F0[k])for k in keys);x=np.zeros((len(keys),N,40),np.float32);y=np.zeros_like(x);valid=np.zeros((len(keys),N),bool)
   for j,k in enumerate(keys):n=len(F0[k]);x[j,:n]=F0[k];y[j,:n],valid[j,:n]=T[k]
   lp,e=m(torch.tensor(x));Y=torch.tensor(y);V0=torch.tensor(valid);weighted=Y*w;ce=-(lp*weighted).sum(-1)[V0].sum()/weighted.sum(-1)[V0].sum()
   bce=F.binary_cross_entropy_with_logits(e[V0],Y[:,:,:39][V0],reduction='none');pos=Y[:,:,:39][V0];frame=(bce*(1+7*pos)).mean()
   local,la,lb,sn,cn,ps,fs=loss_for_segments(e,[M[k]for k in keys]);event=ce*0;pn=nn=cells=0;ep=en=hard=0.
   if True:
    rows,cells,hard=event_plan(e,keys,G,F0,step);event,pn,nn,ep,en=event_loss(e,rows,N);stats.update('event_'+r[-1]for r in rows)
   loss=ce+.5*frame+.3*local+.75*event
   assert torch.isfinite(loss);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
   stats.update('samples_'+p[0]for p,c,i in keys);stats['examples']+=len(keys);stats['valid_frames']+=int(V0.sum());stats['segment_supported']+=sn;stats['critical_supported']+=cn;stats['positive_episodes']+=pn;stats['negative_episodes']+=nn;stats['screen_cells']+=cells
   losses.append([float(t.detach())for t in (ce,frame,local,la,lb,event)]+[ps,fs,ep,en,hard])
   if (step+1)%24==0:print(arm,step+1,np.mean(losses[-24:],0).tolist(),round(time.monotonic()-start,1),flush=True)
  f=P/(arm+'-model.pt');torch.save(m.state_dict(),f);(P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(f),base=INIT,init_residual_zero=True,init_sha=init_sha,init_max_error=init_max,mode=arm,params=sum(v.numel()for v in m.parameters()),updates=len(S),counts=stats,schedule_sha=sha(P/'schedule.json'),feature_sha=sha(P/'feature-receipt.json'),last24=np.mean(losses[-24:],axis=0).tolist(),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
