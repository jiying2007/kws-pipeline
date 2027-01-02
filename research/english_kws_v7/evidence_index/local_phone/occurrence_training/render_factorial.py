"""Actual same-ID native duration rerender: Piper must match original PCM.
Kitten mismatch is retained as a new waveform co-owned with its marks, never attached
to old PCM; new CHECK renders fresh ordinary words."""
from pathlib import Path
import sys,json,collections,hashlib,time
import numpy as np,onnxruntime as ort
from flite_native import Flite
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1350_query_coverage'
sys.path[:0]=[str(D),str(R/'v1310_kitten'),str(R/'v1347_reciprocal')]
from native import encode,style_row
from piper_marks import native_marks
from local_model import PHONES
from render import C
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest();ix=lambda p:PHONES.index(p.rstrip('012'))
A=R/'v1317_new_roots/assets/piper';B=R/'v1310_kitten/assets'
CHECK=[('say','S EY1','twice','T W AY1 S'),('pronounce','P R AH0 N AW1 N S','gently','JH EH1 N T L IY0')]
def main():
 root=sys.argv[1];global P;sel=J(P/'selection.json')
 carriers=[("mention","M EH1 N SH AH0 N","once","W AH1 N S"),("speak","S P IY1 K","today","T AH0 D EY1")]
 O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 if root=='piper':
  from piper_tts import PiperVoice
  if sha(A/'marked.onnx')!='de70f1613610e38c32faced9f67aa1ea152e0357c5ff873d30406f5597064bd1':raise ValueError('Piper graph')
  inv=J(A/'piper.json')['phoneme_id_map'];V=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'));M=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider'])
 elif root=='kitten':
  if [sha(B/n)for n in ('kitten_tts_2_pico_en.onnx','voices_en.npz','vocab.json')]!=['1968e082b71154a1e0e64ebea01d659b75683729b23869d021e183364dcd338a','48496124eef320b70ccf741d871e401889597d5e14e15e6b2116bdc6100f1a0c','f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046']:raise ValueError('Kitten graph')
  M=ort.InferenceSession(str(B/'kitten_tts_2_pico_en.onnx'),O,providers=['CPUExecutionProvider']);voc=J(B/'vocab.json');voices=np.load(B/'voices_en.npz')
 else:flite=Flite()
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
  elif root=='kitten':
   ids,groups,symbols=encode(parts,voc)
   if old is not None and ids[0].tolist()!=old['native_ids']:raise ValueError('Kitten ids')
   x,ds=M.run(None,dict(input_ids=ids,style=style_row(voices[source],ids),speed=np.array([1.],np.float32)));ds=ds.reshape(-1);hop=600;up,down=2,3;clock=np.r_[0,np.cumsum(ds)*hop*up/down];qs=[ix(v)for q in parts for v in q];marks=[(float(clock[a]),float(clock[b]),p)for(a,b),p in zip(groups,qs)];lo=sum(len(q)for q in parts[:bi]);hi=lo+len(parts[bi]);bm=marks[lo:hi];span=[bm[0][0],bm[-1][1]];ok=True;unknown=[]
  else:
   y,ss,rate=flite.render(phrase,source);words=phrase.lower().strip('.').split();target=words[bi];marks=[];bm=[];unknown=[]
   for a,b,sym,word in ss:
    if sym.upper() not in PHONES:
     unknown.append([a*16000,b*16000,sym]);continue
    mark=[a*16000,b*16000,ix(sym.upper())];marks.append(mark)
    if word==target:bm.append(mark)
   span=[bm[0][0],bm[-1][1]] if bm else None
   ok=bool(bm and len(bm)==len(parts[bi]) and [m[2]for m in bm]==[ix(p)for p in parts[bi]])
   return y,dict(marks=marks,body_marks=bm,span=span,qualified=ok,unknown=unknown,native_duration_count=len(ss),native_duration_sum=ss[-1][1],native_samples=len(y),native_rate=rate,segment_receipt=ss)
  x=x.reshape(-1);y=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,up,down)),-32768,32767).astype(np.int16)
  if not np.isfinite(x).all() or any(a<0 or b<a or b>len(y)+1 for a,b,_ in marks):raise ValueError('clock')
  return y,dict(marks=marks,body_marks=bm,span=span,qualified=bool(ok),unknown=unknown,native_duration_count=len(ds),native_duration_sum=float(ds.sum()),native_samples=len(x),native_ids=np.asarray(ids).reshape(-1).tolist(),native_symbols=symbols)
 out=[];audio={};t0=time.monotonic()
 voice={'piper':{'TRAIN':['673','674'],'CAL':['675'],'LOCKED':['677']},'kitten':{'TRAIN':['edith','frank'],'CAL':['otis'],'LOCKED':['eleanor']},'flite':{'TRAIN':['rms','kal16'],'CAL':['slt'],'LOCKED':['awb']}}[root]
 route={'piper':'native_text_G2P','kitten':'injected_ARPAbet','flite':'native_text_G2P'}[root]
 for i,p in enumerate(sel['families']):
  split=p['split'];source=voice[split][(i//3)%len(voice[split])]
  for c,t in enumerate(p['contexts']):
   for role,w in enumerate(p['words']):
    parts=t['pre_phones']+[p['phones'][role]]+t['post_phones'];bi=len(t['pre_phones']);phrase=' '.join((t['pre']+' '+w+' '+t['post']).split())+'.';y,m=render(parts,bi,phrase,source)
    key=f'{split}|{i}|{root}|{c}|{role}';audio[key]=y;out.append(dict(split=split,pair=i*2+c,role=role,root=root,source=source,route=route,input_text=phrase,family=i,carrier=c,panel=t['panel'],phrase_pos=p['phrase_pos'],pre=t['pre'],post=t['post'],pre_phones=t['pre_phones'],post_phones=t['post_phones'],words=p['words'],qs=p['phones'],position=p['position'],intent=p['intent'],cell=p['cell'],key=key,raw_sha=H(y),raw_samples=len(y),offset=3200,**m))
   if len(out)%48==0:print(root,len(out),flush=True)
 f=P/(root+'-raw.npz');np.savez_compressed(f,**audio)
 assets=flite.assets if root=='flite'else {n:sha(p)for n,p in (('marked.onnx',A/'marked.onnx'),('piper.json',A/'piper.json'))}if root=='piper'else{n:sha(B/n)for n in ('kitten_tts_2_pico_en.onnx','voices_en.npz','vocab.json')}
 (P/(root+'-align.json')).write_text(json.dumps(dict(rows=out,raw_sha=sha(f),assets=assets,route=route,selection_sha=sha(P/'selection.json'),elapsed=time.monotonic()-t0),separators=(',',':'))+'\n')
 print(root,'done',len(out),flush=True)
if __name__=='__main__':main()
