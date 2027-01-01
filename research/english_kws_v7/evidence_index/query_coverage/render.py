"""Frozen lexicon -> full-sentence TTS, split-stratified voices and carriers.
No selection based on audio scores, no target words, raw PCM plus nominal marks."""
from pathlib import Path
import json,hashlib,sys,collections,time
import numpy as np,onnxruntime as ort
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent;sys.path[:0]=[str(R/'v1310_kitten'),str(R/'v1347_reciprocal')]
from native import encode,style_row
from piper_marks import native_marks
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
A=R/'v1317_new_roots/assets/piper';B=R/'v1310_kitten/assets';C={
 'TRAIN':[('say','S EY1','again','AH0 G EH1 N'),('tell','T EH1 L','now','N AW1'),('please say','P L IY1 Z|S EY1','once','W AH1 N S'),('now tell','N AW1|T EH1 L','slowly','S L OW1 L IY0')],
 'CAL':[('repeat','R IH0 P IY1 T','once','W AH1 N S'),('please tell','P L IY1 Z|T EH1 L','again','AH0 G EH1 N')],
 'LOCKED':[('now say','N AW1|S EY1','today','T AH0 D EY1'),('repeat','R IH0 P IY1 T','slowly','S L OW1 L IY0')]}
def main():
 root=sys.argv[1]
 if root not in ('piper','kitten'):raise ValueError('root')
 D=J(P/'selection.json');O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 if root=='piper':
  from piper_tts import PiperVoice
  if [sha(A/n) for n in ('piper.onnx','piper.json','marked.onnx')]!=['10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195','b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3','de70f1613610e38c32faced9f67aa1ea152e0357c5ff873d30406f5597064bd1']:raise ValueError('Piper SHA')
  inv=J(A/'piper.json')['phoneme_id_map'];V=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'));M=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider']);B0=ort.InferenceSession(str(A/'piper.onnx'),O,providers=['CPUExecutionProvider'])
 else:
  if [sha(B/n)for n in ('kitten_tts_2_pico_en.onnx','voices_en.npz','vocab.json')]!=['1968e082b71154a1e0e64ebea01d659b75683729b23869d021e183364dcd338a','48496124eef320b70ccf741d871e401889597d5e14e15e6b2116bdc6100f1a0c','f96ba7baac25095152c28d9d23bca33685cd7411aad802f9fb1c9a3d2b06d046']:raise ValueError('Kitten SHA')
  M=ort.InferenceSession(str(B/'kitten_tts_2_pico_en.onnx'),O,providers=['CPUExecutionProvider']);VOC=J(B/'vocab.json');voices=np.load(B/'voices_en.npz')
 rows=[];audio={};parity=[];start=time.monotonic();sources={'piper':{'TRAIN':[650,651],'CAL':[652],'LOCKED':[653]},'kitten':{'TRAIN':['edith','frank'],'CAL':['eleanor'],'LOCKED':['eleanor']}}[root]
 for split,F in [('TRAIN',D['train']),*D['held'].items()]:
  for i,p in enumerate(F):
   for j,source in enumerate(sources[split]):
    cs=[(i+j*2)%len(C[split])] if split=='TRAIN'else list(range(len(C[split])))
    for carrier in cs:
     pre,pp,post,po=C[split][carrier];preparts=[v.split()for v in pp.split('|')];postparts=[po.split()]
     for role,w in enumerate(p['words']):
      q=p['phones'][role];parts=preparts+[q]+postparts;bi=len(preparts);phrase=f'{pre} {w} {post}.';k=f'{split}|{i}|{root}|{source}|{carrier}|{role}';t0=time.monotonic()
      if root=='piper':
       s=V.phonemize(phrase.capitalize())
       if len(s)!=1:raise ValueError(('sentence split',phrase))
       s=s[0];ids=V.phonemes_to_ids(s);z=np.array([ids],np.int64);args=dict(input=z,input_lengths=np.array([len(ids)],np.int64),scales=np.array([0.,1.,0.],np.float32),sid=np.array([source],np.int64));x,d=M.run(None,args);d=d.reshape(-1);symbols=''.join(s)
       if len(rows)<4:
        raw=B0.run(None,args)[0];er=float(np.max(abs(raw-x)));parity.append(er)
        if er>1e-5:raise ValueError('graph parity')
       hop=256;up,down=320,441
       try:
        _,_,qual,ws=native_marks(parts,symbols,ids,d,inv,hop,up/down);span=ws[bi];ok=qual[bi]
       except ValueError:
        # Keep waveform and explicit uncertainty; never silently drop held data.
        span=None;ok=False
      else:
       ids,groups,symbols=encode(parts,VOC);x,d=M.run(None,dict(input_ids=ids,style=style_row(voices[source],ids),speed=np.array([1.],np.float32)));d=d.reshape(-1);hop=600;up,down=2,3
       lo=sum(len(v)for v in preparts);hi=lo+len(q);a,b=groups[lo][0],groups[hi-1][1];span=[float(sum(d[:a])*hop*up/down),float(sum(d[:b])*hop*up/down)];ok=True;ids=ids[0].tolist()
      x=x.reshape(-1)
      if len(d)!=len(ids)or not np.isfinite(x).all():raise ValueError('duration')
      y=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,up,down)),-32768,32767).astype(np.int16)
      if span is not None and not 0<=span[0]<span[1]<=len(y):span=None;ok=False
      audio[k]=y;rows.append(dict(split=split,family=i,root=root,source=str(source),carrier=carrier,words=p['words'],qs=p['phones'],role=role,key=k,phrase=phrase,nominal_span=span,native_qualified=bool(ok),pcm_sha=H(y),samples=len(y),rail=int(np.sum(abs(y.astype(np.int32))>=32767)),native_ids=ids,symbols=symbols,seconds=time.monotonic()-t0,stratum=p.get('stratum'),intent=p.get('intent',True)))
   if (i+1)%12==0:print(root,split,i+1,'renders',len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
 a=P/(root+'-renders.npz');np.savez_compressed(a,**audio);(P/(root+'-renders.json')).write_text(json.dumps(dict(rows=rows,archive_sha=sha(a),selection_sha=sha(P/'selection.json'),parity=parity,elapsed=time.monotonic()-start),separators=(',',':'))+'\n');print(root,len(rows),'done',flush=True)
if __name__=='__main__':main()
