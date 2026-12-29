import json,hashlib,sys,time,ctypes as C,collections
from pathlib import Path
import numpy as np,torch,onnxruntime as ort
sys.path[:0]=['v1134/public','v1244_wide','v1265_clock']
from zipa_frontend import fbank_native
from ipa_contract import canonical_ipa,target_ipa
from length_contract import contrastive,strict_cutoff
from clock_contract import checked_singleton_shape
from input_adapter import Correction
P=Path('/tmp/v1269_input');V7=Path('/tmp/v1268_teacher');PB=Path('/tmp/v1269_input_b');O=P/'warm';O.mkdir(exist_ok=True);J=lambda p:json.load(open(p));sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();h=lambda p:hashlib.sha256(p.tobytes()).hexdigest()
V={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in Path('v1134/assets/tokens.txt').read_text().splitlines()};IPA=J('v1095/plan.json')['phone_map']['ipa'];E=V['▁'];enc=lambda q:tuple(V[c]for c in canonical_ipa(target_ipa(q,IPA),True))
L=C.CDLL(str(Path('v1255_stream/libexact.so').resolve()));pr=L.kws_recent_prepare;pr.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p];f=L.kws_ctc_exact_prepared;f.argtypes=[C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t,C.POINTER(C.c_double)]
def prep(l):
 l=np.ascontiguousarray(l,np.float32);y=np.empty((len(l),l.shape[1]+1),np.float64);assert pr(l.ctypes.data,*l.shape,y.ctypes.data)==0;return y
def exact(a,q):
 q=np.array(q,np.uint16);v=C.c_double();assert f(a.ctypes.data,len(a),a.shape[1]-1,q.ctypes.data,len(q),C.byref(v))==0;return v.value
T=J(P/'train-result.json');M={};arms=('reconstruction','task');torch.set_num_threads(1)
for arm in arms:
 w=P/(arm+'.npz');assert sha(w)==T[arm]['sha'];z=np.load(w);m=Correction(torch.tensor(z['mean']),torch.tensor(z['std']));m.load_state_dict({a:torch.tensor(v)for a,v in z.items()});M[arm]=m.eval()
o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;graph=Path('v1143/assets/large-int8.onnx');assert sha(graph)=='b1e0dd76507e8f851ad13f43f77d1f745f876b6e33c1527f2e2fed9de1f20704';G=ort.InferenceSession(str(graph),o,providers=['CPUExecutionProvider'])
oldT={k.removeprefix('teacher|'):v for k,v in J('v1265_clock/prefix-freeze.json')['thresholds'].items()if k.startswith('teacher|')}
C0=Path('v1256_stress');R=J(C0/'streams.json');assert sha(C0/'streams.npz')==R['stream_sha'];CZ=np.load(C0/'streams.npz')
def items(board):
 if board=='cal':
  q=R['parts']['cal']['queries'];rows=[]
  for r in R['parts']['cal']['streams']:
   raw=CZ[r['key']];assert h(raw)==r['sha']
   for slot in r['slots']:rows.append((slot,raw[slot['start']:slot['end']],0,raw[max(0,slot['start']-5120):slot['start']]))
  return q,rows
 root=V7 if board=='exposed10'else PB if board.startswith('B') else P;D=J(root/'fresh-streams.json');ZZ=np.load(root/'fresh-streams.npz');assert sha(root/'fresh-streams.npz')==D['sha'];q=D['queries'];rows=[]
 for r in D['streams']:
  cl=ZZ['paired|'+r['key']].astype(np.float64);nz=ZZ['noise|'+r['key']].astype(np.float64)
  assert h(ZZ['paired|'+r['key']])==r['sha_paired'] and h(ZZ['noise|'+r['key']])==r['sha_noise']
  for slot in r['slots']:
   lo,end=slot['start'],slot['end'];x=cl[lo:end];n=nz[lo:end]-x;level=20 if board.endswith('20')else 10
   gain=0. if board.endswith('clean')else np.sqrt(np.mean(x*x)/max(np.mean(n*n),1e-20))*10**(-level/20);v=x+gain*n;scale=min(1.,32760/max(1.,float(np.max(abs(v)))))
   for off in ((0,160)if board.endswith('10')else (0,)):
    cut=end+16*off;p=np.clip(np.rint((cl[lo:cut]+gain*(nz[lo:cut]-cl[lo:cut]))*scale),-32768,32767).astype(np.int16);ctxlo=max(0,lo-5120);ctx=np.clip(np.rint((cl[ctxlo:lo]+gain*(nz[ctxlo:lo]-cl[ctxlo:lo]))*scale),-32768,32767).astype(np.int16);rows.append((slot,p,off,ctx))
 return q,rows
freeze=dict(scope='Diagnostic warm preceding 320ms actual input, independently framed history concatenated with exact reset crop fbank, not full streaming frontend. Same-slot raw fbank unchanged. Fixed old noisy CAL; each candidate CAL cannot lower old floor. Same exact unmodified ZIPA graph, raw fbank vs learned causal correction and fixed 50 percent residual mix. Exposed V1268 and two new ordinary boards, 10dB two physical cuts, 20/clean nominal. No held fitting.',old_thresholds=oldT,arms=arms,graph_sha=sha(graph),train_sha=sha(P/'train-result.json'));(O/'eval-freeze.json').write_text(json.dumps(freeze,indent=2)+'\n');out={};calls=0;fw=collections.Counter()
for b in ('cal','B10'):
 Q,items0=items(b);qp=[[enc(p)for p in q['paths']]for q in Q];scores={a:[]for a in arms};rr=[]
 for i,(slot,p,off,ctx) in enumerate(items0):
  fb=fbank_native(p);ff={};history=fbank_native(ctx) if len(ctx)>=400 else np.empty((0,80),np.float32);joined=np.concatenate([history,fb],axis=0)
  with torch.no_grad():
   for a in arms:ff[a]=M[a](torch.tensor(joined[None]))[0,len(history):].numpy();fw['adapter']+=1
  y={}
  for a in arms:
   z,ll=G.run(None,dict(x=ff[a][None].astype(np.float32),x_lens=np.array([len(fb)],np.int64)));n=checked_singleton_shape(len(fb),z.shape,[int(ll[0])]);fw['graph']+=1
   y[a]=prep(z[0])
  for arm in arms:
   memo={};row=[]
   for q,ps in zip(Q,qp):
    vs=[]
    for path in ps:
     k=path
     if k not in memo:memo[k]=max(exact(y[arm],path),exact(y[arm],(E,)+path))/len(path);calls+=2
     vs.append(memo[k])
    row.append(contrastive(vs[0],vs[1:]))
   scores[arm].append(row)
  rr.append(dict(origin=slot['origin'],group=slot['group'],role=slot['role'],lane=slot['lane'],conditional=slot['conditional'],cross_supported=slot['cross_supported'],offset=off,pcm_sha=h(p),feature_sha=h(fb),task_feature_sha=h(ff['task']),context_samples=len(ctx),context_sha=h(ctx)))
  if (i+1)%48==0:print(b,i+1,flush=True)
 if b=='cal':
  cuts={}
  for arm in arms:
   for l in 'AB':
    for band in ('short','long'):
     neg=[scores[arm][i][j]for i,r in enumerate(rr)for j,q in enumerate(Q)if q['lane']==l and q['band']==band and not(r['role']==0 and r['group']==q['group'])];v=strict_cutoff(neg);cuts[arm,l,band]=max(oldT[l+'|'+band],v) if v is not None else oldT[l+'|'+band]
  (O/'calibration.json').write_text(json.dumps({'|'.join(k):v for k,v in cuts.items()},indent=2)+'\n')
 result={}
 for arm in arms:
  for mode in ('oldfloor','conservative'):
   n=collections.defaultdict(collections.Counter)
   for i,r in enumerate(rr):
    for j,q in enumerate(Q):
     l,bb=q['lane'],q['band'];v=scores[arm][i][j];th=oldT[l+'|'+bb]if mode=='oldfloor'else cuts[arm,l,bb];pos=r['role']==0 and r['group']==q['group'];hit=v>=th;n[l,r['offset']].update(intent=int(pos),qual=int(pos and r['cross_supported']),hit=int(pos and hit),qual_hit=int(pos and r['cross_supported']and hit),finite_qual=int(pos and r['cross_supported'] and np.isfinite(v)),false=int(not pos and hit))
   result[arm+'|'+mode]={'|'.join(map(str,k)):dict(v)for k,v in n.items()}
 for a,z in scores.items():np.savez_compressed(O/(b+'-'+a+'-scores.npz'),scores=np.asarray(z,np.float64))
 (O/(b+'-rows.json')).write_text(json.dumps(rr,indent=2)+'\n');out[b]=result;(O/'eval-result.json').write_text(json.dumps(dict(results=out,forwards=dict(fw),paths=calls),indent=2)+'\n');print(b,'done',dict(fw),calls,flush=True)
