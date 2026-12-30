"""Eight direct fused-band oracle combinations, matched physical 10 dB/clean crops.
No adaptation, no target, no changed head or thresholds. Exposed historical board."""
import sys,json,hashlib,collections,time,resource
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
P=Path(__file__).resolve().parent;R=P.parent/'restore';V1272=P.parent/'v1272';OLD=R/'KWS-V1271-Large-Direct-Gradient'
sys.path[:0]=[str(V1272),str(R/'KWS-V1134-V1142-ZIPA-Private-Evidence-20261228.zip/v1134/public'),str(R/'KWS-V1244-Wide-CTC-Length-Calibration/v1244_wide')]
from native_large import load_large
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from fusion import bands,mix
J=lambda p:json.load(open(p)); h=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,x): (P/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
torch.set_num_threads(3);torch.set_num_interop_threads(1)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (OLD/'tokens.txt').read_text().splitlines()};IPA=J(R/'KWS-V1095-V1101-General-Phoneme-Pretraining-Private-20261227.zip/v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
D=J(OLD/'fresh-streams.json');Z=np.load(OLD/'fresh-streams.npz');assert sha(OLD/'fresh-streams.npz')==D['sha'];Q=D['queries'];qps=[[enc(p)for p in q['paths']]for q in Q];qu=list(dict.fromkeys(p for ps in qps for p in ps));ix={p:j for j,p in enumerate(qu)}
old=J(OLD/'native/calibration.json');cut=np.asarray([old['base|'+q['lane']+'|'+q['band']]for q in Q]);prior_rows=J(V1272/'fresh10-rows.json');prior_scores=np.load(V1272/'fresh10-base-scores.npz')['scores']
def paths(y,n,ps):
 lp=y.double().transpose(0,1).expand(-1,len(ps),-1);length=n.repeat(len(ps));tl=torch.tensor([len(p)for p in ps])
 def c(pre):
  a=[(E,)+q if pre else q for q in ps]
  return -F.ctc_loss(lp,torch.tensor([v for q in a for v in q]),length,tl+int(pre),reduction='none',zero_infinity=False)
 return (torch.maximum(c(False),c(True))/tl).numpy()
rows=[];pcms=[]
for r in D['streams']:
 cl=Z['paired|'+r['key']].astype(np.float64);nz=Z['noise|'+r['key']].astype(np.float64)
 assert h(Z['paired|'+r['key']])==r['sha_paired'] and h(Z['noise|'+r['key']])==r['sha_noise']
 for s in r['slots']:
  if s['group']%2:continue
  lo,end=s['start'],s['end'];x=cl[lo:end];n=nz[lo:end]-x;gain=np.sqrt(np.mean(x*x)/max(np.mean(n*n),1e-20))*10**(-10/20)
  scale=min(1.,32760/max(1.,float(np.max(abs(x+gain*n)))));scale_clean=min(1.,32760/max(1.,float(np.max(abs(x)))))
  for off in (0,160):
   stop=end+16*off;c=np.clip(np.rint(cl[lo:stop]*scale_clean),-32768,32767).astype(np.int16);n=np.clip(np.rint((cl[lo:stop]+gain*(nz[lo:stop]-cl[lo:stop]))*scale),-32768,32767).astype(np.int16)
   assert c.shape==n.shape and len(c)==stop-lo
   rows.append(dict(origin=s['origin'],group=s['group'],role=s['role'],lane=s['lane'],offset=off,cross_supported=s['cross_supported'],clean_pcm_sha=h(c),noise_pcm_sha=h(n),samples=len(c),clean_scale=scale_clean,noise_scale=scale));pcms.append((c,n))
assert [x['noise_pcm_sha']for x in rows]==[x['pcm_sha']for x in prior_rows]
G=load_large(V1272/'large.pth');reg=bands(tuple(G.encoder.encoder_dim));assert reg==((5,0,512),(4,512,768),(3,768,1024))
names=J(V1272/'freeze.json')['names'];assert all(n.startswith(('encoder.encoders.4.','encoder.encoders.5.')) for n in names)
save('freeze.json',dict(base='6fe202ccd0304686694939ea8a8c5e41e7fa0a7c',teacher=sha(V1272/'large.pth'),widths=list(G.encoder.encoder_dim),regions=reg,mask_convention='bit0 stack5 0:512, bit1 stack4 512:768, bit2 stack3 768:1024; 1=same physical clip clean donor',rows=len(rows),queries=len(Q),scope='All historical V1272 selected ordinary physical slots, both 0/+160 visible cuts, no fitting, all query competitors. Oracle not deployment. Each negative own donor. Same baseline threshold.'))
save('rows.json',rows)
cap={};stacks={}
handle=G.encoder.downsample_output.register_forward_pre_hook(lambda mod,args:cap.update(fused=args[0].detach().clone()))
hs=[]
for j,m in enumerate(G.encoder.encoders):
 def hk(mod,ins,out,i=j):stacks[i]=out.detach().clone()
 hs.append(m.register_forward_hook(hk))
def infer(p):
 cap.clear()
 f=fbank_native(p);y,n=G(torch.tensor(f[None]),torch.tensor([len(f)]));assert 'fused' in cap
 return y,n,cap['fused']
def head(x):return G.ctc_output(G.encoder.downsample_output(x).permute(1,0,2))
# The capture hook would overwrite cap during head calls, but fused donors are immutable local copies.
scores=np.empty((8,len(rows),len(Q)),np.float64);margins=np.empty_like(scores);full=np.empty_like(scores);par=[];count=collections.Counter();t=time.monotonic()
with torch.no_grad():
 for i,(c,n) in enumerate(pcms):
  yc,nc,fc=infer(c);count['encoder_forward']+=1
  if i==0:
   assert all(torch.equal(fc[...,lo:hi],stacks[j][...,lo:hi]) for j,lo,hi in reg)
   for x in hs:x.remove()
   hs=[]
  yn,nn,fn=infer(n);count['encoder_forward']+=1
  assert torch.equal(nc,nn) and fc.shape==fn.shape and yc.shape==yn.shape
  for mask in range(8):
   z=mix(fc,fn,reg,mask);yh=head(z);count['head_forward']+=1
   if mask in (0,7):
    want=yn if mask==0 else yc;err=float((yh-want).abs().max());par.append(err);assert err==0.,err
    assert torch.equal(z,fn if mask==0 else fc)
   v=paths(yh,nn,qu);count['paths']+=2*len(qu)
   for j,ps in enumerate(qps):
    a=[float(v[ix[x]]) for x in ps];f=a[0];alt=max(a[1:]);full[mask,i,j]=f;margins[mask,i,j]=f-alt if np.isfinite(f) and np.isfinite(alt) else (np.inf if np.isfinite(f) else -np.inf)
    scores[mask,i,j]=f if f>alt else -np.inf
  if (i+1)%24==0:print(i+1,dict(count),flush=True)
handle.remove()
for x in hs:x.remove()
ok=np.isfinite(prior_scores)&np.isfinite(scores[0]);err=float(np.max(np.abs(prior_scores[ok]-scores[0][ok])));disagree=int(np.count_nonzero(np.isfinite(prior_scores)!=np.isfinite(scores[0])));assert err<.001 and disagree==0
np.savez_compressed(P/'scores.npz',scores=scores,full=full,margins=margins)
assert sha(V1272/'large.pth')==J(P/'freeze.json')['teacher']
save('receipt.json',dict(counts=count,donor_parity_max=max(par),donor_parity_pairs=len(par),prior_mask0_score_delta=err,prior_mask0_finite_disagreement=disagree,score_sha=sha(P/'scores.npz'),seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,channel_source_sentinel='all three slices exactly match actual source stack outputs on first clean native inference'))
print('done',dict(count),err,flush=True)
