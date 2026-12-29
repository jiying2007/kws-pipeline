"""Actual native frozen ZIPA Small exact CTC gradient contract, no training."""
import sys,json,hashlib,ctypes as C
from pathlib import Path
import numpy as np,torch
from native_teacher import Small,prepare
P=Path(__file__).resolve().parent;B=Path('/tmp/v1268_teacher');D=Path('/tmp/v1269_input')
sys.path[:0]=['v1134/public',str(D)]
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from input_adapter import Correction
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
par=J(P/'parity-result.json');assert par['max_abs']<.001 and par['path_winner_disagreement']==0 and par['path_max_abs']<.001
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (P/'tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
L=C.CDLL(str(Path('v1255_stream/libexact.so').resolve()));pr=L.kws_recent_prepare;pr.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p];exact=L.kws_ctc_exact_prepared;exact.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_double)]
def cscore(lp,q):
 a=np.ascontiguousarray(lp,np.float32);z=np.empty((len(a),a.shape[1]+1),np.float64);assert pr(a.ctypes.data,*a.shape,z.ctypes.data)==0
 def f(seq):
  v=C.c_double();p=np.array(seq,np.uint16);assert exact(z.ctypes.data,len(z),z.shape[1]-1,p.ctypes.data,len(p),C.byref(v))==0;return v.value
 return max(f(q),f((E,)+q))/len(q)
torch.set_num_threads(2);torch.set_num_interop_threads(1)
m=Small();m.load_state_dict(torch.load(P/'small.pth',weights_only=True,map_location='cpu'),strict=True);m=prepare(m)
z=np.load(D/'task.npz');a=Correction(torch.tensor(z['mean']),torch.tensor(z['std']));a.load_state_dict({k:torch.tensor(v)for k,v in z.items()});a.eval()
R=J(B/'train-receipt.json');Z=np.load(B/'train-pcm.npz');look={}
for src in J('v1254_corpus/design.json')['sources']['train']:
 for r in J(Path('v1254_corpus')/src/'report.json')['rows']:look[r['sha']]=r
ix=[]
for l in 'AB':ix+=[i for i in J(D/'direction-freeze.json')['indices']if R['rows'][i]['kind']==l and R['rows'][i]['clean_sha']in look][:4]
(P/'gradient-freeze.json').write_text(json.dumps(dict(indices=ix,eps=[.01,.003],directions=['task','clean_oracle','random_band'],objectives=['actual_path','actual_vs_fixed_alternative'],scope='Frozen actual native model; normalized complete CTC max with/without leading marker; foil fixed first different role before query; no calibrate/fit.',C_exact='v1255_stream/libexact.so'),indent=2))
def score(lp,l,q):
 def f(p):return -torch.nn.functional.ctc_loss(lp.transpose(0,1),torch.tensor(p),l,torch.tensor([len(p)]),reduction='sum',zero_infinity=False)
 return torch.maximum(f(q),f((E,)+q))/len(q)
rng=np.random.default_rng(1270);out=[];fw=0;paths=0;maxc=0.
for i in ix:
 r=R['rows'][i];p=Z[f'{i}|noise'];cl=Z[f'{i}|clean'];assert h(p)==r['noise_new_pcm_sha'] and h(cl)==r['clean_new_pcm_sha'];x=fbank_native(p);xc=fbank_native(cl);z=torch.tensor(x[None],requires_grad=True);n=torch.tensor([len(x)]);ps=look[r['clean_sha']]['paths'];role=look[r['clean_sha']]['role'];q=enc(ps[role]);fo=enc(ps[(role+1)%len(ps)])
 lp,l=m(z,n);fw+=1;v=score(lp,l,q);f=score(lp,l,fo);paths+=4
 true_lp=lp[0].detach().numpy();diff=max(abs(float(v.detach())-cscore(true_lp,q)),abs(float(f.detach())-cscore(true_lp,fo)));maxc=max(maxc,diff);assert diff<1e-3
 g0=torch.autograd.grad(v,z,retain_graph=True)[0];g1=torch.autograd.grad(v-f,z)[0];assert torch.isfinite(g0).all() and torch.isfinite(g1).all()
 with torch.no_grad():
  ds={'task':a(z.detach())[0].numpy()-x,'clean_oracle':xc-x,'random_band':np.broadcast_to(np.repeat(rng.normal(size=8),10)[None,:],x.shape)}
  for k,d in ds.items():
   d=torch.tensor((d/np.sqrt(np.mean(d*d))).astype(np.float32)[None]);ad=[float((g*d).sum())for g in (g0,g1)];fd={}
   for eps in (.01,.003):
    vals=[]
    for sign in (-1,1):
     y,ll=m(z.detach()+sign*eps*d,n);fw+=1;a0=score(y,ll,q);a1=score(y,ll,fo);paths+=4;vals.append([float(a0),float(a0-a1)])
    fd[str(eps)]=((np.array(vals[1])-np.array(vals[0]))/(2*eps)).tolist()
   out.append(dict(i=i,lane=r['kind'],direction=k,autograd=ad,fd=fd,grad_norm=[float(g0.norm()),float(g1.norm())]))
 print('gradient',i,fw,flush=True)
res={}
for j,k in enumerate(('actual_path','actual_vs_fixed_alternative')):
 a=np.array([v['autograd'][j]for v in out]);b=np.array([v['fd']['0.01'][j]for v in out]);c=np.array([v['fd']['0.003'][j]for v in out]);res[k]=dict(n=len(a),max_abs=float(abs(a-b).max()),median_abs=float(np.median(abs(a-b))),pearson=float(np.corrcoef(a,b)[0,1]),above_noise=int(sum(abs(a)>.02)),sign_agree_above_noise=int(((abs(a)>.02)&(np.sign(a)==np.sign(b))).sum()),finite_difference_stability_median=float(np.median(abs(b-c))))
(P/'gradient-result.json').write_text(json.dumps(dict(forwards=fw,paths=paths,C_exact_max_delta=maxc,summary=res,rows=out),indent=2)+'\n');print(res,flush=True)
