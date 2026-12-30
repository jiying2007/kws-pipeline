"""Pre-frozen independent artificial noise draws on the old ordinary V1271 families."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';V3=P.parent/'v1273_fusion';OLD=R/'KWS-V1271-Large-Direct-Gradient'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from event_noise import variants
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x):(P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
def paths(y,n,ps):
 lp=y.double().transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(q)for q in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps];return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return (torch.maximum(c(False),c(True))/tl).numpy()
D=J(OLD/'fresh-streams.json');Z=np.load(OLD/'fresh-streams.npz');assert sha(OLD/'fresh-streams.npz')==D['sha'];Q=D['queries'];qps=[[enc(p)for p in q['paths']]for q in Q];qu=list(dict.fromkeys(p for ps in qps for p in ps));ix={p:j for j,p in enumerate(qu)}
prior=J(V3/'route-prior1271-rows.json')
freeze=dict(scope='Same exposed V1271 context0 ordinary word families, 72 physical slots, all roles, same cuts and all 18 queries. A distinct independently seeded 10dB artificial nonstationary two-band noise recipe frozen before training, not fresh lexical or human source. Same-scale clean and noise; no candidate fit/calibration.',source_sha=D['sha'],prior_rows_sha=sha(V3/'route-prior1271-rows.json'),noise_config='event_noise.variants(hold=True); seed SHA256 v1276-hold and source/slot origin; no sampled audio')
save('hold-freeze.json',freeze)
G=load_large(V2/'large.pth');L=G.encoder.encoders[5];cap={}
def capture(mod,args,kw):
 mask=kw['src_key_padding_mask'];assert len(args)==1 and kw['chunk_size']==-1 and kw['feature_mask']==1. and kw['attn_mask']is None and not mask.any()
 cap.update(entry=args[0].detach().clone(),mask=mask.detach().clone())
he=L.register_forward_pre_hook(capture,with_kwargs=True);hf=G.encoder.downsample_output.register_forward_pre_hook(lambda m,a:cap.update(fused=a[0].detach().clone()))
arrays={};pcms={};rows=[];base={t:[]for t in ('clean','hold')};nfw=0;npth=0;par=0.;t0=time.monotonic()
with torch.no_grad():
 for r in D['streams']:
  cl=Z['paired|'+r['key']];assert h(cl)==r['sha_paired']
  for s in r['slots']:
   if s['group']%2:continue
   lo,end=s['start'],s['end'];p=cl[lo:end+2560];seed=int.from_bytes(hashlib.sha256(('v1276-hold|'+s['origin']).encode()).digest()[:8],'little');waves,rc=variants(p,0,end-lo,seed,True)
   for off in (0,160):
    i=len(rows);rr=prior[i];assert rr['origin']==s['origin']and rr['offset']==off;rr={k:v for k,v in rr.items()if k not in ('clean_pcm_sha','noise_pcm_sha')};rr['noise']=rc
    stop=min(len(p),end-lo+16*off)
    for tag,w in waves.items():
     pcm=w[:stop];rr[tag+'_pcm_sha']=h(pcm);f=torch.tensor(fbank_native(pcm)[None]);y,n=G(f,torch.tensor([f.shape[1]]));nfw+=1;x=cap['entry'];z=cap['fused'];mask=cap['mask'];assert tuple(mask.shape)==(1,(len(x)+1)//2)and len(x)==len(z)==int(n[0])
     yp=G.ctc_output(G.encoder.downsample_output(z).permute(1,0,2));par=max(par,float((yp-y).abs().max()));assert par==0.
     key=f'{i}|{tag}';arrays[key+'|entry']=x.numpy();arrays[key+'|fused']=z.numpy();pcms[key]=pcm
     v=paths(y,n,qu);npth+=2*len(qu);out=[]
     for ps in qps:
      a=[float(v[ix[p]])for p in ps];out.append(a[0]if a[0]>max(a[1:])else -np.inf)
     base[tag].append(out)
    rows.append(rr)
    if len(rows)%32==0:print('hold capture',len(rows),flush=True)
assert len(rows)==len(prior)==144
for tag,a in base.items():arrays['base|'+tag]=np.asarray(a,np.float64)
hf.remove();he.remove();np.savez_compressed(P/'event-hold-cache.npz',**arrays);np.savez_compressed(P/'event-hold-pcm.npz',**pcms);save('hold-rows.json',rows)
save('hold-receipt.json',dict(rows=len(rows),encoder_forward=nfw,head_noop_forward=nfw,paths=npth,head_noop_parity=par,cache_sha=sha(P/'event-hold-cache.npz'),pcm_sha=sha(P/'event-hold-pcm.npz'),seconds=time.monotonic()-t0))
print('done',nfw,npth,flush=True)
