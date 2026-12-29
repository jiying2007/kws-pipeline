"""TRAIN internal hold: compare actual frozen teacher vs differentiable surrogate local sequence directional differences."""
import json,hashlib,time,sys
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F,onnxruntime as ort
from input_adapter import Correction,Surrogate
sys.path[:0]=['v1134/public','v1265_clock']
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from clock_contract import checked_singleton_shape
P=Path('/tmp/v1269_input');B=Path('/tmp/v1268_teacher');J=lambda p:json.load(open(p));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
R=J(B/'train-receipt.json');Z=np.load(B/'train-pcm.npz');tr=J(P/'train-freeze.json');V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in Path('v1134/assets/tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];lead=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
T=J(P/'train-result.json');models={}
for k in ('surrogate','reconstruction','task'):
 w=P/(k+'.npz');assert sha(w)==T[k]['sha'];z=np.load(w);m=(Surrogate if k=='surrogate'else Correction)(torch.tensor(z['mean']),torch.tensor(z['std']));m.load_state_dict({a:torch.tensor(v)for a,v in z.items()});m.eval();models[k]=m
torch.set_num_threads(1);o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1
g=Path('v1143/assets/large-int8.onnx');assert sha(g)=='b1e0dd76507e8f851ad13f43f77d1f745f876b6e33c1527f2e2fed9de1f20704';model=ort.InferenceSession(str(g),o,providers=['CPUExecutionProvider'])
rng=np.random.default_rng(126934);pick=[]
for lane in ('A','B','wide'):
 cand=[i for i in tr['internal_val']if R['rows'][i]['kind']==lane and R['rows'][i]['support']]
 pick+=list(map(int,rng.choice(cand,min(12,len(cand)),replace=False)))
(P/'direction-freeze.json').write_text(json.dumps(dict(indices=pick,feature_step_rms=.25,directions=['reconstruction','task','clean_oracle','random_band'],scope='TRAIN internal held only; all directions fixed before actual graph query; symmetric finite difference of exact normalized full path logp, no threshold fit or candidate promotion; original INT8 non-smooth possible.'),indent=2))
def score(lp,q):
 lp=torch.tensor(lp,dtype=torch.float32);n=torch.tensor([len(lp)])
 def c(p):return float(F.ctc_loss(lp[:,None],torch.tensor(p),n,torch.tensor([len(p)]),reduction='none',zero_infinity=False)[0])
 return -min(c(q),c((lead,)+q))/len(q)
rs=[];fw=0
with torch.no_grad():
 for i in pick:
  r=R['rows'][i];q=enc(r['path']);x=fbank_native(Z[f'{i}|noise']);c=fbank_native(Z[f'{i}|clean']);a=torch.tensor(x[None]);directions={k:models[k](a)[0].numpy()-x for k in ('reconstruction','task')};directions['clean_oracle']=c-x;directions['random_band']=np.repeat(rng.normal(size=8),10)[None,:]*np.ones_like(x)
  for k,d in directions.items():
   norm=float(np.sqrt(np.mean(d*d)));assert norm>0;d=d*.25/norm;val={}
   for sign in (-1,1):
    f=(x+sign*d).astype(np.float32);z,ll=model.run(None,dict(x=f[None],x_lens=np.asarray([len(f)],np.int64)));n=checked_singleton_shape(len(f),z.shape,[int(ll[0])]);y=models['surrogate'](torch.tensor(f[None]),torch.tensor([len(f)]))[0].numpy();fw+=1
    val[sign]=[score(z[0],q),score(y,q)]
   ds=(np.array(val[1])-np.array(val[-1]))/.5;rs.append(dict(i=i,kind=r['kind'],direction=k,teacher=float(ds[0]),surrogate=float(ds[1])))
  print('direction',i,fw,flush=True)
stats={}
for k in ('all','reconstruction','task','clean_oracle','random_band'):
 a=np.array([[r['teacher'],r['surrogate']]for r in rs if k=='all'or r['direction']==k]);stats[k]=dict(count=len(a),sign_agreement=int((np.sign(a[:,0])==np.sign(a[:,1])).sum()),pearson=float(np.corrcoef(a.T)[0,1]),teacher_positive=int((a[:,0]>0).sum()),surrogate_positive=int((a[:,1]>0).sum()))
(P/'direction-result.json').write_text(json.dumps(dict(forwards=fw,surrogate_forwards=fw,exact_paths=fw*4,rows=rs,summary=stats),indent=2)+'\n');print(stats,flush=True)
