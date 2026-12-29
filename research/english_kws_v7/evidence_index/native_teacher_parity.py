"""Real checkpoint verification: strict-load and singleton FP32 ONNX/native output parity.
No gradient or training until this proof succeeds."""
import sys,json,hashlib,time
from pathlib import Path
import numpy as np,torch,onnxruntime as ort
from native_teacher import Small,prepare
sys.path[:0]=['v1134/public','v1265_clock']
from zipa_frontend import fbank_native
from clock_contract import checked_singleton_shape
from ipa_contract import canonical_ipa,target_ipa
P=Path(__file__).resolve().parent;B=Path('/tmp/v1268_teacher');D=Path('/tmp/v1269_input')
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb')as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
meta=J(P/'small-metadata.json');assets={v['rfilename']:v for v in meta['siblings']}
for f,k in [('small.pth','zipa_small_crctc_500000_avg10.pth'),('small-fp32.onnx','model.onnx')]:
 assert sha(P/f)==assets[k]['lfs']['sha256'] and (P/f).stat().st_size==assets[k]['size']
assert (P/'tokens.txt').read_bytes()==Path('v1211/assets/small-tokens.txt').read_bytes()==Path('v1134/assets/tokens.txt').read_bytes()
torch.set_num_threads(2);torch.set_num_interop_threads(1)
m=Small();state=torch.load(P/'small.pth',map_location='cpu',weights_only=True);assert isinstance(state,dict) and all(isinstance(v,torch.Tensor)for v in state.values());m.load_state_dict(state,strict=True);del state
m=prepare(m)
o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;G=ort.InferenceSession(str(P/'small-fp32.onnx'),o,providers=['CPUExecutionProvider'])
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (P/'tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
def score(lp,q):
 n=torch.tensor([len(lp)]);t=torch.tensor([len(q)])
 def c(p):return float(torch.nn.functional.ctc_loss(torch.tensor(lp)[:,None],torch.tensor(p),n,torch.tensor([len(p)]),reduction='none',zero_infinity=False)[0])
 return -min(c(q),c((E,)+q))/len(q)
R=J(B/'train-receipt.json');Z=np.load(B/'train-pcm.npz');rr=J(D/'direction-freeze.json')['indices'];ix=[]
for lane in ('A','B','wide'):ix+=[i for i in rr if R['rows'][i]['kind']==lane][:4]
look={}
for src in J('v1254_corpus/design.json')['sources']['train']:
 for a in J(Path('v1254_corpus')/src/'report.json')['rows']:look[a['sha']]=a
rows=[]
with torch.no_grad():
 for i in ix:
  r=R['rows'][i]
  ps=[enc(x)for x in look[r['clean_sha']]['paths']] if r['clean_sha'] in look else [enc(r['path'])]
  for tag in ('clean','noise'):
   p=Z[f'{i}|{tag}'];assert h(p)==r[tag+'_new_pcm_sha'];f=fbank_native(p);x=torch.tensor(f[None]);n=torch.tensor([len(f)]);z,l=m(x,n)
   y,ll=G.run(None,dict(x=f[None],x_lens=np.array([len(f)],np.int64)));nn=checked_singleton_shape(len(f),y.shape,[int(ll[0])]);assert int(l[0])==nn and z.shape==y.shape
   a=z[0].numpy();b=y[0];d=abs(a-b);s0=[score(a,q)for q in ps];s1=[score(b,q)for q in ps];assert np.isfinite(s0).all() and np.isfinite(s1).all();rows.append(dict(i=i,tag=tag,lane=r['kind'],pcm_sha=h(p),rows=nn,max_abs=float(d.max()),mean_abs=float(d.mean()),argmax_disagreement=int((a.argmax(-1)!=b.argmax(-1)).sum()),path_max_abs=float(np.max(abs(np.array(s0)-s1))),path_winner_native=int(np.argmax(s0)),path_winner_onnx=int(np.argmax(s1))))
   print(rows[-1],flush=True)
result=dict(scope='Actual frozen 64M Small official PTH, same pinned FP32 ONNX, exact token bytes, strict weights, native fbank actual singleton valid rows; no quantized comparison, no target training.',params=sum(t.numel()for t in m.parameters()),pairs=len(rows),native_forward=len(rows),onnx_forward=len(rows),max_abs=max(r['max_abs']for r in rows),mean_abs=float(np.mean([r['mean_abs']for r in rows])),argmax_disagreement=sum(r['argmax_disagreement']for r in rows),all_rows=sum(r['rows']for r in rows),path_max_abs=max(r['path_max_abs']for r in rows),path_winner_disagreement=sum(r['path_winner_native']!=r['path_winner_onnx']for r in rows),detail=rows)
(P/'parity-result.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items()if k!='detail'},flush=True)
