import sys,json,hashlib,time
from pathlib import Path
import numpy as np,torch
from native_large import load_large
sys.path[:0]=['v1134/public','v1265_clock']
from ipa_contract import canonical_ipa,target_ipa
P=Path(__file__).resolve().parent;B=Path('/tmp/v1268_teacher');J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb')as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
w=P/'large.pth';assert w.stat().st_size==1200525608 and sha(w)=='13c3e0bb320bfe46f33910a60e241d6292fc2aa49ba78584fc8025f1f052eca5'
r=J(P/'reference-receipt.json');assert sha(P/'reference-post.npz')==r['post_sha'] and sha(P/'reference-features.npz')==r['feature_sha'];Z=np.load(P/'reference-post.npz');F=np.load(P/'reference-features.npz');R=J(B/'train-receipt.json')
torch.set_num_threads(2);torch.set_num_interop_threads(1);m=load_large(w);params=sum(t.numel()for t in m.parameters());print('strict load',params,flush=True)
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in Path('v1134/assets/tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
def score(lp,q):
 n=torch.tensor([len(lp)])
 def c(p):return float(torch.nn.functional.ctc_loss(torch.tensor(lp)[:,None],torch.tensor(p),n,torch.tensor([len(p)]),reduction='none',zero_infinity=False)[0])
 return -min(c(q),c((E,)+q))/len(q)
look={}
for src in J('v1254_corpus/design.json')['sources']['train']:
 for a in J(Path('v1254_corpus')/src/'report.json')['rows']:look[a['sha']]=a
rows=[]
with torch.no_grad():
 for a in r['rows']:
  k=a['key'];x=F[k];y=Z[k];assert h(x)==a['feature_sha'] and h(y)==a['post_sha'];z,l=m(torch.tensor(x[None]),torch.tensor([len(x)]));assert int(l[0])==a['rows'] and z[0].shape==y.shape
  b=z[0].numpy();d=abs(b-y);v=R['rows'][a['i']];ps=[enc(x)for x in look[v['clean_sha']]['paths']] if v['clean_sha'] in look else [enc(v['path'])]
  s0=[score(b,q)for q in ps];s1=[score(y,q)for q in ps];assert np.isfinite(s0).all() and np.isfinite(s1).all()
  rows.append(dict(a,max_abs=float(d.max()),mean_abs=float(d.mean()),argmax_disagreement=int((b.argmax(-1)!=y.argmax(-1)).sum()),path_max_abs=float(np.max(abs(np.array(s0)-s1))),path_winner_native=int(np.argmax(s0)),path_winner_onnx=int(np.argmax(s1))));print(k,rows[-1]['max_abs'],flush=True)
res=dict(params=params,pairs=len(rows),native_forward=len(rows),onnx_forward=r['forwards'],max_abs=max(v['max_abs']for v in rows),mean_abs=float(np.mean([v['mean_abs']for v in rows])),argmax_disagreement=sum(v['argmax_disagreement']for v in rows),all_rows=sum(v['rows']for v in rows),path_max_abs=max(v['path_max_abs']for v in rows),path_winner_disagreement=sum(v['path_winner_native']!=v['path_winner_onnx']for v in rows),detail=rows,scope='Same Large checkpoint PTH and FP32 ONNX from pinned release, sequential public asset admission; exact input fbank and fixed reference posteriors; no INT8 float parity claim.')
(P/'parity-result.json').write_text(json.dumps(res,indent=2)+'\n');print({k:v for k,v in res.items()if k!='detail'},flush=True)
