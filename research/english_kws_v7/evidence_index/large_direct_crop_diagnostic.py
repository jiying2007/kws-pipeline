"""Held ordinary local TRAIN-group crop diagnostic; deterministic renderer boundaries, no held fitting."""
import sys,json,hashlib,ctypes as C,collections
from pathlib import Path
import numpy as np,torch,onnxruntime as ort
P=Path(__file__).resolve().parent;B=Path('/tmp/v1268_teacher');D=Path('/tmp/v1269_input')
sys.path[:0]=['v1134/public','v1265_clock',str(D)]
from zipa_frontend import fbank_native
from clock_contract import checked_singleton_shape
from ipa_contract import canonical_ipa,target_ipa
from input_adapter import Correction
J=lambda p:json.load(open(p));h=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in Path('v1134/assets/tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
L=C.CDLL(str(Path('v1255_stream/libexact.so').resolve()));pr=L.kws_recent_prepare;pr.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p];ex=L.kws_ctc_exact_prepared;ex.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_double)]
def paths(lp,qs):
 a=np.ascontiguousarray(lp,np.float32);z=np.empty((len(a),a.shape[1]+1),np.float64);assert pr(a.ctypes.data,*a.shape,z.ctypes.data)==0
 def f(seq):
  v=C.c_double();p=np.array(seq,np.uint16);assert ex(z.ctypes.data,len(z),z.shape[1]-1,p.ctypes.data,len(p),C.byref(v))==0;return v.value
 return [max(f(q),f((E,)+q))/len(q)for q in qs]
torch.set_num_threads(1);o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1;G=ort.InferenceSession('v1143/assets/large-int8.onnx',o,providers=['CPUExecutionProvider'])
m={}
for arm in ('direct','reconstruction'):
 z=np.load(P/(arm+'.npz'));a=Correction(torch.tensor(z['mean']),torch.tensor(z['std']));a.load_state_dict({k:torch.tensor(v)for k,v in z.items()});m[arm]=a.eval()
R=J(B/'train-receipt.json');Z=np.load(B/'train-pcm.npz');look={}
for src in J('v1254_corpus/design.json')['sources']['train']:
 for r in J(Path('v1254_corpus')/src/'report.json')['rows']:look[r['sha']]=r
ix=[]
for l in 'AB':
 v=[i for i in J(D/'direction-freeze.json')['indices']if R['rows'][i]['kind']==l and R['rows'][i]['clean_sha']in look][:8];ix+=v
(P/'crop-freeze.json').write_text(json.dumps(dict(indices=ix,scope='TRAIN internal held local controls with exact original renderer bounds. Same paired PCM/noise, no normalization, padded vs exact renderer crop vs crop+160ms. Relative correct-role path winner only diagnostic, not target or FAR.',views=['padded','render','render+160'],arms=['base','reconstruction','direct']),indent=2))
out=[];fw=0;count=0
for i in ix:
 r=R['rows'][i];a=look[r['clean_sha']];qs=[enc(q)for q in a['paths']];role=a['role']
 for tag in ('clean','noise'):
  x=Z[f'{i}|{tag}'];assert h(x)==r[tag+'_new_pcm_sha'] and len(x)==a['samples']
  for name,p in [('padded',x),('render',x[a['render_start']:a['render_end']]),('render+160',x[a['render_start']:min(len(x),a['render_end']+2560)])]:
   f=fbank_native(p);ff={'base':f}
   with torch.no_grad():
    for arm,model in m.items():ff[arm]=model(torch.tensor(f[None]))[0].numpy()
   for arm,y in ff.items():
    z,ll=G.run(None,dict(x=y[None],x_lens=np.array([len(f)],np.int64)));n=checked_singleton_shape(len(f),z.shape,[int(ll[0])]);sc=paths(z[0],qs);fw+=1;count+=2*len(qs)
    win=int(np.argmax(sc));other=max(v for j,v in enumerate(sc)if j!=role)
    out.append(dict(i=i,lane=r['kind'],tag=tag,view=name,arm=arm,role=role,hit=bool(win==role and np.isfinite(sc[role])),margin=float(sc[role]-other)if np.isfinite(sc[role]-other)else None,pcm_sha=h(p)))
 print('crop',i,fw,flush=True)
stats=collections.defaultdict(collections.Counter)
for v in out:stats['|'.join(v[k]for k in ('lane','tag','view','arm'))].update(n=1,correct=int(v['hit']))
(P/'crop-result.json').write_text(json.dumps(dict(forwards=fw,paths=count,rows=out,summary={k:dict(v)for k,v in stats.items()}),indent=2)+'\n')
print({k:dict(v)for k,v in stats.items()},flush=True)
