import json,hashlib,sys
from pathlib import Path
import numpy as np,onnxruntime as ort,onnx
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent;A=R/'v1317_new_roots/assets/piper';sys.path.insert(0,str(R/'v1308_pairs'));from marks import map_spans
sys.path.insert(0,str(R/'restore/oldmarks/v1305_marks'));from patch import patch
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
assert sha(A/'piper.onnx')=='10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195' and sha(A/'piper.json')=='b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3'
m=onnx.load(A/'piper.onnx');patch(m);onnx.save(m,A/'marked.onnx')
D=J(P/'design.json');IPA=J(R/'restore/v1095/v1095/plan.json')['phone_map']['ipa'];c=J(A/'piper.json');O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL;M=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider']);base=ort.InferenceSession(str(A/'piper.onnx'),O,providers=['CPUExecutionProvider']);out={};rows=[];par=[]
for r in D['rows']:
 if not r['source'].startswith('piper'):continue
 vid=int(r['source'].split('-')[1]);assert 0<=vid<c['num_speakers'];inv=c['phoneme_id_map'];ids=list(inv['^']);groups=[]
 def add_chars(chars):
  for ch in chars:ids.extend(inv[ch]);ids.extend(inv['_'])
 for j,part in enumerate(r['parts']):
  if j:add_chars(' ')
  for p in part:
   a=p.rstrip('012');s=int(p[-1])if p[-1].isdigit()else 0;sym='ə'if a=='AH'and s==0 else'ɚ'if a=='ER'and s==0 else IPA[a]
   if s==1:add_chars('ˈ')
   elif s==2:add_chars('ˌ')
   start=len(ids);add_chars(sym);groups.append((start,len(ids)))
 add_chars('.');ids.extend(inv['$']);ids=np.array([ids],np.int64);sc=np.array([c['inference']['noise_scale'],c['inference']['length_scale'],c['inference']['noise_w']],np.float32)
 args=dict(input=ids,input_lengths=np.array([ids.shape[1]],np.int64),scales=sc,sid=np.array([vid],np.int64))
 x,ds=M.run(None,args);x=x.reshape(-1);ds=ds.reshape(-1);assert len(ds)==ids.shape[1]and np.isfinite(x).all()
 if len(par)<6:
  args=dict(args,scales=np.array([0.,1.,0.],np.float32));a=base.run(None,args)[0];b,_=M.run(None,args);err=float(np.max(abs(a-b)));assert a.shape==b.shape and err<1e-5;par.append(dict(source=r['source'],max_error=err))
 z=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,320,441)),-32768,32767).astype(np.int16);sp=map_spans(ds,groups,256,320,441,len(x),len(z));k=str(r['i']);out[k]=z;rows.append(dict(r,origin=k,sha=H(z),samples=len(z),native_samples=len(x),hop=256,ratio=[320,441],duration=ds.tolist(),ids=ids[0].tolist(),groups=groups,spans=sp,critical_span=sp[r['critical']],clipped=int((abs(z.astype(int))>=32767).sum())))
 if len(rows)%16==0:print(len(rows),flush=True)
assert len(rows)==96 and len(set(r['sha']for r in rows))==96
np.savez_compressed(P/'piper-renders.npz',**out);(P/'piper-renders.json').write_text(json.dumps(dict(rows=rows,archive_sha=sha(P/'piper-renders.npz'),original_model_sha=sha(A/'piper.onnx'),patched_model_sha=sha(A/'marked.onnx'),config_sha=sha(A/'piper.json'),parity=par),indent=2)+'\n')
