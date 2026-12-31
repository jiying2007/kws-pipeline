"""Verify duration graph reproduces raw PCM and attribute BOS-pad boundary shifts."""
import json,hashlib
from pathlib import Path
import numpy as np,onnxruntime as ort
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent;A=R/'v1317_new_roots/assets/piper';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
D=J(P/'board.json');F=J(P/'design.json')['families'];c=J(A/'piper.json');inv=c['phoneme_id_map'];O=ort.SessionOptions();O.intra_op_num_threads=3;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL;M=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider'])
B=ort.InferenceSession(str(A/'piper.onnx'),O,providers=['CPUExecutionProvider']);rows=[]
for r in D['rows']:
 if r['condition']!='clean':continue
 sy=r['legacy_symbols']if r['arm'].startswith('legacy')else r['text_symbols'];space=[i for i,s in enumerate(sy)if s==' '];assert len(space)==2
 lo,hi=space[0]+1,space[1];body=sy[lo:hi];phone=F[r['family']]['contrast'][r['role']].lower();phone={'r':'ɹ'}.get(phone,phone);ix=[i for i,s in enumerate(body)if s==phone];assert len(ix)==1,(r['body'],body,phone)
 i=lo+ix[0]
 haspad=r['arm']in ('legacy_pad','text')
 start=(2 if haspad else 1)+sum(len(inv[x])+1 for x in sy[:i]);end=start+len(inv[sy[i]])+1;seq=r['ids'];arr=np.array([seq],np.int64);args=dict(input=arr,input_lengths=np.array([len(seq)],np.int64),scales=np.array([0.,1.,0.],np.float32),sid=np.array([int(r['source'])],np.int64))
 x,d=M.run(None,args);x=x.reshape(-1);d=d.reshape(-1);assert len(d)==len(seq);z=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,320,441)),-32768,32767).astype(np.int16);v=B.run(None,args)[0].reshape(-1);zz=np.clip(np.rint(resample_poly(v.astype(float)*.75*32768,320,441)),-32768,32767).astype(np.int16);assert H(zz)==r['origin_sha'];assert v.shape==x.shape
 err=float(np.max(abs(v-x)));lsb=int(np.max(abs(z.astype(int)-zz.astype(int))));assert err<1e-5 and lsb<=1,(r['key'],err,lsb)
 # durations to output sample ratio, with pad. Includes following interleaved PAD to match earlier mark convention.
 a=int(round(sum(d[:start])*256*320/441));b=int(round(sum(d[:end])*256*320/441))
 rows.append(dict(key=r['key'],i=r['i'],arm=r['arm'],l=lo,h=hi,phone=phone,span=[a,b],pad_duration=float(d[1])if haspad else None,ids_sha=H(arr),origin_sha=H(z),duration=d.tolist(),sample_count=len(z),max_float_error=err,max_pcm_lsb=lsb))
 if len(rows)%32==0:print(len(rows),flush=True)
(P/'mark-receipt.json').write_text(json.dumps(dict(rows=rows,actual_examples=len(rows),marked_graph_sha=sha(A/'marked.onnx'),scope='Offline raw PCM parity with at most 1 LSB difference for all deterministic marked graph renders, span includes following PAD. No independent true boundary claim.'),indent=2)+'\n')
