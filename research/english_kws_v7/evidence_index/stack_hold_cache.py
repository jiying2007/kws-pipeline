"""Capture unchanged native evaluation input once while the independently trained FF arm runs."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V2=P.parent/'v1272';OLD=R/'KWS-V1271-Large-Direct-Gradient';EX=R/'KWS-V1269-Teacher-Input-Adaptation/v1269_input_b'
sys.path[:0]=[str(V2),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public')]
from native_large import load_large
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
def paths(y,n,ps):
 lp=y.double().transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps]
  return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return (torch.maximum(c(False),c(True))/tl).numpy()
G=load_large(V2/'large.pth');L=G.encoder.encoders[5];cap={}
def capture(mod,args,kw):
 mask=kw['src_key_padding_mask'];assert len(args)==1 and kw['chunk_size']==-1 and kw['feature_mask']==1. and kw['attn_mask']is None and not mask.any()
 cap.update(entry=args[0].detach().clone(),mask=mask.detach().clone())
he=L.register_forward_pre_hook(capture,with_kwargs=True);hf=G.encoder.downsample_output.register_forward_pre_hook(lambda m,a:cap.update(fused=a[0].detach().clone()))
receipt={}
for board,root in [('prior1271',OLD),('prior1269B',EX)]:
 D=J(root/'fresh-streams.json');Z=np.load(root/'fresh-streams.npz');assert sha(root/'fresh-streams.npz')==D['sha'];Q=D['queries'];qps=[[enc(p)for p in q['paths']]for q in Q];qu=list(dict.fromkeys(p for ps in qps for p in ps));ix={p:j for j,p in enumerate(qu)};prior=J(P/('route-'+board+'-rows.json'));arrays={};base={t:[]for t in ('clean','noise')};nfw=0;npath=0;t0=time.monotonic();rows=[];par=0.
 with torch.no_grad():
  for r in D['streams']:
   cl=Z['paired|'+r['key']].astype(np.float64);nz=Z['noise|'+r['key']].astype(np.float64);assert h(Z['paired|'+r['key']])==r['sha_paired'] and h(Z['noise|'+r['key']])==r['sha_noise']
   for s in r['slots']:
    if board=='prior1271' and s['group']%2:continue
    lo,end=s['start'],s['end'];x=cl[lo:end];n=nz[lo:end]-x;gain=np.sqrt(np.mean(x*x)/max(np.mean(n*n),1e-20))*10**(-10/20)
    s0=min(1.,32760/max(1.,float(np.max(abs(x)))));s1=min(1.,32760/max(1.,float(np.max(abs(x+gain*n)))))
    for off in (0,160):
     stop=end+16*off;i=len(rows);rr=prior[i];assert rr['origin']==s['origin']and rr['offset']==off
     C=np.clip(np.rint(cl[lo:stop]*s0),-32768,32767).astype(np.int16);N=np.clip(np.rint((cl[lo:stop]+gain*(nz[lo:stop]-cl[lo:stop]))*s1),-32768,32767).astype(np.int16)
     assert h(C)==rr['clean_pcm_sha']and h(N)==rr['noise_pcm_sha']
     for tag,p in [('clean',C),('noise',N)]:
      f=torch.tensor(fbank_native(p)[None]);y,n=G(f,torch.tensor([f.shape[1]]));nfw+=1;x=cap['entry'];z=cap['fused'];mask=cap['mask'];assert tuple(mask.shape)==(1,(len(x)+1)//2)and len(x)==len(z)==int(n[0])
      # Exact head no-op and all-path baseline parity; no new candidate is loaded.
      yp=G.ctc_output(G.encoder.downsample_output(z).permute(1,0,2));par=max(par,float((yp-y).abs().max()));assert par==0.
      arrays[f'{i}|{tag}|entry']=x.numpy();arrays[f'{i}|{tag}|fused']=z.numpy();v=paths(y,n,qu);npath+=2*len(qu)
      out=[]
      for ps in qps:
       a=[float(v[ix[p]])for p in ps];out.append(a[0]if a[0]>max(a[1:])else -np.inf)
      base[tag].append(out)
     rows.append(rr)
     if len(rows)%32==0:print(board,'capture',len(rows),flush=True)
 assert rows==prior
 delta={}
 for tag,a0 in base.items():
  a=np.asarray(a0);b=np.load(P/('route-'+board+'-'+tag+'-base-scores.npz'))['scores'];ok=np.isfinite(a)&np.isfinite(b);assert np.array_equal(np.isfinite(a),np.isfinite(b));delta[tag]=float(np.max(np.abs(a[ok]-b[ok])));assert delta[tag]<.001;arrays['base|'+tag]=a
 f=P/('stack-hold-'+board+'.npz');np.savez_compressed(f,**arrays)
 receipt[board]=dict(rows=len(rows),encoder_forward=nfw,head_noop_forward=nfw,path_count=npath,head_noop_parity=par,base_score_delta=delta,sha=sha(f),seconds=time.monotonic()-t0)
 (P/'stack-hold-cache-partial.json').write_text(json.dumps(receipt,indent=2)+'\n')
 del arrays
hf.remove();he.remove()
(P/'stack-hold-cache-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt,flush=True)
