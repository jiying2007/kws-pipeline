"""True final-stack adaptation, same TRAIN and frozen paired target as V1274."""
import sys,json,hashlib,time,collections,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';OLD=R/'KWS-V1271-Large-Direct-Gradient'
B=R/'KWS-V1268-Teacher-Adaptation-Noise-Location';D=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input';Q=R/'KWS-V1254-Qualified-Context-Corpus-Teacher/v1254_corpus';W=R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from internal_adapter import InternalAdapters
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from stack_entry import EntryResidual
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x): (P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(W/'plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
def scores(y,n,ps):
 lp=y.transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps]
  return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return torch.maximum(c(False),c(True))/tl
R0=J(B/'train-receipt.json')['rows'];Z=np.load(B/'train-pcm.npz');split=J(D/'train-freeze.json');assert not set(split['train'])&set(split['internal_val'])
look={}
for root in J(Q/'design.json')['sources']['train']:
 for a in J(Q/root/'report.json')['rows']:look[a['sha']]=a
F0=J(P/'route-freeze.json');layout={int(k):v for k,v in F0['layout'].items()};schedule=F0['schedule'];assert set(layout)<=set(split['train'])
NAMES=[f'encoder.encoders.5.encoder.layers.{l}.feed_forward{f}.in_proj'for l in range(4)for f in (1,2,3)]
freeze=dict(scope='Two matched 122880-param arms: rank120 bounded zero-init entry residual before real final stack and rank8 LoRA across all 12 actual final-stack FF projections. Same 256 steps x4 schedule from V1274, frozen earlier encoder/other two direct bands/native head. Actual captured stack input/masks, strict no-op parity. True real native stack gradient with clean direct-band reconstruction/full CTC+margin and identity. No candidate hold fitting.',base='6fe202ccd0304686694939ea8a8c5e41e7fa0a7c',teacher=F0['teacher'],route_freeze_sha=sha(P/'route-freeze.json'),route_train_sha=sha(P/'route-train-result.json'),source_probe_sha=sha(P/'receipt.json'),schedule_count=len(schedule),names=NAMES,entry_rank=120,ff_rank=8,lr=.0006)
save('stack-freeze.json',freeze)
G=load_large(V2/'large.pth');L=G.encoder.encoders[5];cap={}
def capture(mod,args,kw):
 assert len(args)==1 and set(kw)=={'chunk_size','feature_mask','src_key_padding_mask','attn_mask'};mask=kw['src_key_padding_mask'];assert kw['chunk_size']==-1 and kw['feature_mask']==1. and kw['attn_mask'] is None and mask.dtype==torch.bool and not mask.any()
 cap.update(entry=args[0].detach().clone(),mask=mask.detach().clone())
hook=L.register_forward_pre_hook(capture,with_kwargs=True)
def run_stack(x,mask):return L(x,chunk_size=-1,feature_mask=1.,attn_mask=None,src_key_padding_mask=mask)
def head(z):return G.ctc_output(G.encoder.downsample_output(z).permute(1,0,2))
FZ=np.load(P/'route-train-hidden.npz');assert sha(P/'route-train-hidden.npz')==J(P/'route-train-result.json')['cache_sha'];FUSED={};X={};MASK={};opts={};rows=[];nfw=0;par=0.;p2=0.;
with torch.no_grad():
 for i in sorted(layout):
  off=layout[i];r=R0[i];a=look.get(r['clean_sha']);q=enc(r['path']);ps=[q]if a is None else [enc(x)for x in a['paths']];role=0 if a is None else a['role'];assert ps[role]==q;opts[i]=(ps,role)
  for tag in ('clean','noise'):
   pcm=Z[f'{i}|{tag}'];assert h(pcm)==r[tag+'_new_pcm_sha']
   if a is not None:pcm=pcm[a['render_start']:min(len(pcm),a['render_end']+16*off)]
   fb=torch.tensor(fbank_native(pcm)[None]);y,n=G(fb,torch.tensor([fb.shape[1]]));nfw+=1;entry=cap['entry'];mask=cap['mask'];z=torch.tensor(FZ[f'{i}|{tag}']);assert len(entry)==len(z)==int(n[0]);assert tuple(mask.shape)==(1,(len(entry)+1)//2)
   out=run_stack(entry,mask);par=max(par,float((out-z[...,:512]).abs().max()));assert par<.001
   yp=head(z);p2=max(p2,float((yp-y).abs().max()));assert p2<.001
   X[i,tag]=entry;MASK[i,tag]=mask;FUSED[i,tag]=z;rows.append(dict(i=i,tag=tag,pcm_sha=h(pcm),entry_sha=h(entry.numpy()),mask_shape=list(mask.shape),mask_sha=h(mask.numpy()),base_band_delta=float((out-z[...,:512]).abs().max())))
  if len(rows)%64==0:print('stack_capture',len(rows),flush=True)
hook.remove()
save('stack-cache-receipt.json',dict(rows=rows,encoder_forward=nfw,stack_noop_forwards=nfw,head_noop_forwards=nfw,stack_max_error=par,head_max_error=p2))
np.savez_compressed(P/'stack-train-entry.npz',**{f'{i}|{tag}':x.numpy()for (i,tag),x in X.items()})
a=torch.cat([x.reshape(-1,512)for x in X.values()],0);mean=a.mean(0);sd=a.std(0,unbiased=False).clamp_min(.05);del a
b=torch.cat([x[...,:512].reshape(-1,512)for x in FUSED.values()],0);sdo=b.std(0,unbiased=False).clamp_min(.05);del b
O={}
for arm in ('entry','ff'):
 torch.manual_seed(127305);m=EntryResidual(mean,sd) if arm=='entry' else InternalAdapters(G,NAMES,8);params=list(m.parameters());assert sum(p.numel()for p in params)==122880
 opt=torch.optim.AdamW(params,lr=.0006,weight_decay=.0001);hist=[];fw=0;pa=0;t=time.monotonic()
 i,tag=schedule[0][0];x=X[i,tag]
 with torch.no_grad():assert torch.allclose(run_stack(m(x) if arm=='entry'else x,MASK[i,tag]),FUSED[i,tag][...,:512],atol=.001,rtol=0)
 for s,batch in enumerate(schedule):
  opt.zero_grad();vv=[]
  for i,tag in batch:
   z=FUSED[i,tag];ref=FUSED[i,'clean'];x=X[i,tag];new=run_stack(m(x) if arm=='entry'else x,MASK[i,tag]);fw+=1
   y=torch.cat((new,z[...,512:]),dim=-1);assert torch.equal(y[...,512:],z[...,512:]);ps,role=opts[i];sc=scores(head(y),torch.tensor([len(y)]),ps);pa+=2*len(ps);assert torch.isfinite(sc).all()
   oth=torch.cat((sc[:role],sc[role+1:]));mar=F.relu(.2-sc[role]+oth).mean() if len(oth) else sc[role]*0
   rec=F.smooth_l1_loss((new-ref[...,:512])/sdo,torch.zeros_like(new));ident=((new-z[...,:512])/sdo).abs().mean();loss=(rec+.15*(-sc[role])+.15*mar+.02*ident)/len(batch);loss.backward();vv.append([float(v.detach())for v in (rec,-sc[role],mar,ident)])
  gn=torch.nn.utils.clip_grad_norm_(params,3);assert torch.isfinite(gn);opt.step();hist.append(np.mean(vv,0).tolist())
  if (s+1)%32==0:
   print(arm,s+1,np.mean(hist[-32:],0),flush=True);np.savez_compressed(P/('stack-'+arm+'-progress.npz'),**{k:v.detach().numpy()for k,v in m.state_dict().items()})
 f=P/('stack-'+arm+'.npz');np.savez_compressed(f,**{k:v.detach().numpy()for k,v in m.state_dict().items()});O[arm]=dict(sha=sha(f),params=sum(p.numel()for p in params),updates=len(hist),presentations=len(hist)*4,stack_forward=fw,head_forward=fw,paths=pa,first=np.mean(hist[:32],0).tolist(),last=np.mean(hist[-32:],0).tolist(),seconds=time.monotonic()-t);save('stack-'+arm+'-history.json',dict(history=hist))
 if arm=='ff':m.close()
save('stack-train-result.json',dict(arms=O,encoder_forward=nfw,stack_noop_forwards=nfw,head_noop_forwards=nfw,cache_sha=sha(P/'stack-train-entry.npz'),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
print('done',O,flush=True)
