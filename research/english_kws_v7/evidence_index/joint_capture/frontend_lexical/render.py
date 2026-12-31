"""Factorial frontend test: isolate BOS-PAD and native text G2P from prior injected mapping."""
import json,hashlib
from pathlib import Path
import numpy as np,onnxruntime as ort
from scipy.signal import resample_poly,lfilter
from piper_tts import PiperVoice
P=Path(__file__).resolve().parent;R=P.parent;A=R/'v1317_new_roots/assets/piper';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
assert sha(A/'piper.onnx')=='10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195' and sha(A/'piper.json')=='b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3'
D=J(P/'design.json');IPA=J(R/'restore/v1095/v1095/plan.json')['phone_map']['ipa'];c=J(A/'piper.json');inv=c['phoneme_id_map'];O=ort.SessionOptions();O.intra_op_num_threads=3;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL;M=ort.InferenceSession(str(A/'piper.onnx'),O,providers=['CPUExecutionProvider'])
voice=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'))
def legacy_symbols(parts):
 out=[]
 for j,part in enumerate(parts):
  if j:out.append(' ')
  for p in part:
   a=p.rstrip('012');s=int(p[-1])if p[-1].isdigit()else 0;sym='ə'if a=='AH'and s==0 else'ɚ'if a=='ER'and s==0 else IPA[a]
   if s==1:out.append('ˈ')
   elif s==2:out.append('ˌ')
   out.extend(sym)
 return out+['.']
def ids(symbols,pad):
 x=list(inv['^'])+(list(inv['_'])if pad else [])
 for ch in symbols:x.extend(inv[ch]);x.extend(inv['_'])
 x.extend(inv['$']);return x
def run(seq,sid):
 x=np.array([seq],np.int64);args=dict(input=x,input_lengths=np.array([x.shape[1]],np.int64),scales=np.array([0.,1.,0.],np.float32),sid=np.array([sid],np.int64));v=M.run(None,args)[0].reshape(-1)
 assert np.isfinite(v).all()
 return np.clip(np.rint(resample_poly(v.astype(float)*.75*32768,320,441)),-32768,32767).astype(np.int16)
rows=[];out={};parity=[]
for r in D['rows']:
 sym=legacy_symbols(r['parts']);text=r['expected'].capitalize()+'.';official=voice.phonemize(text);assert len(official)==1;official=official[0];official_ids=voice.phonemes_to_ids(official);assert official_ids==ids(official,True)
 arms={'legacy':ids(sym,False),'legacy_pad':ids(sym,True),'text_nopad':ids(official,False),'text':official_ids}
 pcm={name:run(seq,int(r['source']))for name,seq in arms.items()}
 # Exact same ids under deterministic scale must replay exactly.
 if len(parity)<8:
  z=run(official_ids,int(r['source']));assert np.array_equal(z,pcm['text']);parity.append(r['i'])
 for a,b in [('legacy','text_nopad'),('legacy_pad','text')]:
  if arms[a]==arms[b]:assert np.array_equal(pcm[a],pcm[b])
 for arm,z in pcm.items():
  p=np.pad(z.astype(float),(3200,3200));rng=np.random.default_rng(np.random.SeedSequence([1319001,r['family'],r['carrier'],int(r['source'])]));w=rng.normal(size=len(p));low=lfilter([1],[1,-.91],w);u=.74*low+.26*w;u=u/np.sqrt(np.mean(u[3200:3200+len(z)]**2))*np.sqrt(np.mean(z.astype(float)**2));mix=p+10**(-5/20)*u;gain=min(1.,.98*32767/max(np.max(abs(p)),np.max(abs(mix))))
  for cond,a in [('clean',p),('5dB',mix)]:
   a=np.rint(a*gain).astype(np.int16);k=f"{r['i']}|{arm}|{cond}";out[k]=a;rows.append(dict(r,arm=arm,condition=cond,key=k,ids=arms[arm],legacy_symbols=sym,text_symbols=official,same_symbols=sym==official,origin_sha=H(z),pcm_sha=H(a),samples=len(z),gain=gain))
 if (r['i']+1)%8==0:print(r['i']+1,flush=True)
np.savez_compressed(P/'audio.npz',**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,archive_sha=sha(P/'audio.npz'),model_sha=sha(A/'piper.onnx'),config_sha=sha(A/'piper.json'),deterministic_replay=parity,scope='Two deterministic noise_scale=0/length=1/noise_w=0, same voice and graph. 2x2 slots text versus legacy explicit phones and native BOS-PAD versus omission. Conditional clean/noise full utterance, same seed per family/carrier/speaker; SNR scaling per clip. No target, no training.'),ensure_ascii=False,indent=2)+'\n');print('rows',len(rows))
