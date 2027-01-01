"""Actual same-ID native duration rerender: Piper must match original PCM.
Kitten mismatch is retained as a new waveform co-owned with its marks, never attached
to old PCM; new CHECK renders fresh ordinary words."""
from pathlib import Path
import sys,json,collections,hashlib,time
import numpy as np,onnxruntime as ort
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1350_query_coverage'
sys.path[:0]=[str(D),str(R/'v1310_kitten'),str(R/'v1347_reciprocal')]
from native import encode,style_row
from piper_marks import native_marks
from local_model import PHONES
from render import C
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest();ix=lambda p:PHONES.index(p.rstrip('012'))
A=R/'v1317_new_roots/assets/piper';B=R/'v1310_kitten/assets'
CHECK=[('say','S EY1','clearly','K L IH1 R L IY0'),('repeat','R IH0 P IY1 T','please','P L IY1 Z')]
def main():
 root=sys.argv[1];d=J(D/'manifest.json');a=D/(root+'-renders.npz');base=J(D/(root+'-renders.json'))
 if sha(a)!=base['archive_sha']:raise ValueError('source archive')
 Z=np.load(a);admitted={(r['family'],r['source'],r['carrier'],r['role']):r for r in d['rows']if r['admitted_train']and r['root']==root and r['condition']=='clean'}
 O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 if root=='piper':
  from piper_tts import PiperVoice
  if sha(A/'marked.onnx')!='de70f1613610e38c32faced9f67aa1ea152e0357c5ff873d30406f5597064bd1':raise ValueError('Piper graph')
  inv=J(A/'piper.json')['phoneme_id_map'];V=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'));M=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider'])
 else:
  if [sha(B/n)for n in ('kitten_tts_2_pico_en.onnx','voices_en.npz','vocab.json')]!=['1968e082b71154a1e0e64ebea01d659b75683729b23869d021e183364dcd338a','48496124eef320b70ccf741d871e401889597d5e14e15e6b2116bdc6100f1a0c','f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046']:raise ValueError('Kitten graph')
  M=ort.InferenceSession(str(B/'kitten_tts_2_pico_en.onnx'),O,providers=['CPUExecutionProvider']);voc=J(B/'vocab.json');voices=np.load(B/'voices_en.npz')
 def render(parts,bi,phrase,source,old=None):
  if root=='piper':
   if old is None:
    s=V.phonemize(phrase.capitalize())
    if len(s)!=1:raise ValueError('sentence')
    symbols=''.join(s[0]);ids=V.phonemes_to_ids(s[0])
   else:ids=old['native_ids'];symbols=old['symbols']
   z=np.array([ids],np.int64);args=dict(input=z,input_lengths=np.array([len(ids)],np.int64),scales=np.array([0.,1.,0.],np.float32),sid=np.array([int(source)],np.int64));x,ds=M.run(None,args);ds=ds.reshape(-1);hop=256;up,down=320,441
   try:
    marks,unknown,qual,words=native_marks(parts,symbols,ids,ds,inv,hop,up/down);span=words[bi];bm=[m for m in marks if m[0]>=span[0]-1e-5 and m[1]<=span[1]+1e-5];ok=qual[bi]and len(bm)==len(parts[bi])and [m[2]for m in bm]==[ix(p)for p in parts[bi]]
   except ValueError:
    marks=[];unknown=[];span=None;bm=[];ok=False
  else:
   ids,groups,symbols=encode(parts,voc)
   if old is not None and ids[0].tolist()!=old['native_ids']:raise ValueError('Kitten ids')
   x,ds=M.run(None,dict(input_ids=ids,style=style_row(voices[source],ids),speed=np.array([1.],np.float32)));ds=ds.reshape(-1);hop=600;up,down=2,3;clock=np.r_[0,np.cumsum(ds)*hop*up/down];qs=[ix(v)for q in parts for v in q];marks=[(float(clock[a]),float(clock[b]),p)for(a,b),p in zip(groups,qs)];lo=sum(len(q)for q in parts[:bi]);hi=lo+len(parts[bi]);bm=marks[lo:hi];span=[bm[0][0],bm[-1][1]];ok=True;unknown=[]
  x=x.reshape(-1);y=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,up,down)),-32768,32767).astype(np.int16)
  if not np.isfinite(x).all() or any(a<0 or b<a or b>len(y)+1 for a,b,_ in marks):raise ValueError('clock')
  return y,dict(marks=marks,body_marks=bm,span=span,qualified=bool(ok),unknown=unknown,native_duration_count=len(ds),native_duration_sum=float(ds.sum()),native_samples=len(x))
 out=[];audio={};train_audio={};t0=time.monotonic()
 for old in base['rows']:
  if old['split']!='TRAIN':continue
  k=old['family'],old['source'],old['carrier'],old['role']
  if k not in admitted:continue
  r=admitted[k];pre,pp,post,po=C['TRAIN'][r['carrier']];preparts=[u.split()for u in pp.split('|')];parts=preparts+[r['qs'][r['role']]]+[po.split()];bi=len(preparts);y,m=render(parts,bi,old['phrase'],r['source'],old)
  old_y=Z[old['key']];exact=H(y)==old['pcm_sha']==r['raw_pcm_sha'] and np.array_equal(y,old_y)
  if root=='piper' and not exact:raise ValueError(('raw parity',old['key'],H(y),old['pcm_sha']))
  if root=='kitten':train_audio[old['key']]=y
  if not m['qualified']:raise ValueError(('admitted mapping',old['key']))
  out.append(dict(split='TRAIN',pair=r['pair'],role=r['role'],root=root,source=r['source'],family=r['family'],words=r['words'],qs=r['qs'],raw_sha=H(y),raw_samples=len(y),source_raw_sha=old['pcm_sha'],source_raw_key=old['key'],raw_parity=bool(exact),old_samples=len(old_y),max_abs_lsb_if_same_length=int(np.max(abs(y.astype(np.int32)-old_y.astype(np.int32)))) if len(y)==len(old_y)else None,offset=3200,**m))
  if len(out)%96==0:print(root,'TRAIN re-render',len(out),round(time.monotonic()-t0,1),flush=True)
 sel=J(P/'check-selection.json');n=0
 for i,p in enumerate(sel['families']):
  for c,(pre,pp,post,po) in enumerate(CHECK):
   preparts=[u.split()for u in pp.split('|')];source='654' if root=='piper'else'eleanor'
   for role,w in enumerate(p['words']):
    parts=preparts+[p['phones'][role]]+[po.split()];bi=len(preparts);phrase=f'{pre} {w} {post}.';y,m=render(parts,bi,phrase,source)
    key=f'CHECK|{i}|{root}|{c}|{role}';audio[key]=y;out.append(dict(split='CHECK',pair=i*2+c,role=role,root=root,source=source,family=i,carrier=c,words=p['words'],qs=p['phones'],position=p['position'],key=key,raw_sha=H(y),raw_samples=len(y),offset=3200,**m));n+=1
   if n%48==0:print(root,'CHECK',n,flush=True)
 if train_audio:
  tr=P/(root+'-new-train-raw.npz');np.savez_compressed(tr,**train_audio)
 f=P/(root+'-check-raw.npz');np.savez_compressed(f,**audio);(P/(root+'-align.json')).write_text(json.dumps(dict(rows=out,check_sha=sha(f),train_count=len(out)-n,check_count=n,source_raw_sha=sha(a),selection_sha=sha(P/'check-selection.json'),elapsed=time.monotonic()-t0),separators=(',',':'))+'\n')
 print(root,'done',len(out),'TRAIN',len(out)-n,'CHECK',n,flush=True)
if __name__=='__main__':main()
