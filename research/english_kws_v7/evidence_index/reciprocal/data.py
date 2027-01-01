"""Actual reciprocal minimal-phone pairs; shared physical padding/noise/gain.
TRAIN only old raw synthetic ordinary words; fresh CAL and LOCKED content."""
import sys,json,collections,hashlib
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
P=Path(__file__).resolve().parent;R=P.parent
sys.path[:0]=[str(R/'v1339_nested_query'),str(R/'v1310_kitten'),str(R/'v1319_lexical/deps')]
from local_data import marks as kitten_marks
from native import encode,style_row
from piper_marks import native_marks
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
A=R/'v1317_new_roots/assets/piper';B=R/'v1310_kitten/assets';cfg=J(A/'piper.json');INV=cfg['phoneme_id_map'];VOC=J(B/'vocab.json')
F=[('fame','game','F EY1 M','G EY1 M'),('cape','gape','K EY1 P','G EY1 P'),('leash','lease','L IY1 SH','L IY1 S'),('chin','gin','CH IH1 N','JH IH1 N'),('hive','five','HH AY1 V','F AY1 V'),('feast','yeast','F IY1 S T','Y IY1 S T'),('tame','dame','T EY1 M','D EY1 M'),('seal','zeal','S IY1 L','Z IY1 L'),('zoom','room','Z UW1 M','R UW1 M'),('sheet','cheat','SH IY1 T','CH IY1 T'),('leak','league','L IY1 K','L IY1 G'),('chalk','talk','CH AO1 K','T AO1 K')]
def phone(r):return tuple(x.rstrip('012')for x in r['parts'][r['body_index']])
def bodyspan(root,r):
 if root=='piper':
  m,u,q,w=native_marks(r['parts'],r['symbols'],r['ids'],r['duration'],INV,r['hop'],r['ratio']);return w[r['body_index']],q[r['body_index']]
 m=kitten_marks(r['parts'],r['duration'],r['ids']);i=sum(len(x)for x in r['parts'][:r['body_index']]);j=i+len(r['parts'][r['body_index']]);return [m[i][0],m[j-1][1]],True
def main():
 import onnxruntime as ort
 from piper_tts import PiperVoice
 groups=[];prior=J(R/'v1346_frozen_head/manifest.json');oldwords={r['body']for r in prior['rows']};assert not oldwords&{x for f in F for x in f[:2]}
 for folder in ('v1326_broad_phone','v1327_context_diversity'):
  for root in ('piper','kitten'):
   f=R/folder;j=J(f/(root+'-renders.json'));a=f/(root+'-renders.npz')
   if sha(a)!=j['archive_sha']:raise ValueError('archive')
   Z=np.load(a);d=collections.defaultdict(dict)
   for r in j['rows']:
    if r['source']=='kitten-eleanor':continue
    k=(r['source'],r['family'],r.get('carrier'),r.get('onset'),r.get('kind'),r.get('split'),tuple(tuple(x)for i,x in enumerate(r['parts'])if i!=r['body_index']))
    if r['role']in d[k]:raise ValueError('duplicate')
    d[k][r['role']]=r
   for k,v in d.items():
    if set(v)!={0,1}:continue
    a,b=phone(v[0]),phone(v[1])
    if len(a)!=len(b)or sum(x!=y for x,y in zip(a,b))!=1:continue
    x=[];span=[];qualification=[]
    for i in (0,1):
     r=v[i];y=Z[r['key']]
     if H(y)!=r['sha']:raise ValueError('origin')
     s,q=bodyspan(root,r);x.append(y);span.append(s);qualification.append(q)
    groups.append(dict(split='TRAIN',root=root,source=v[0]['source'],family=-1,words=[v[i]['body']for i in (0,1)],qs=[list(a),list(b)],x=x,spans=span,qualified=qualification,source_folder=folder))
 # Fixed root-balanced sample; retain only matched nominal mapping for both train roles.
 rng=np.random.default_rng(1347);eligible={r:[g for g in groups if g['root']==r and all(g['qualified'])]for r in ('piper','kitten')};n=min(map(len,eligible.values()));train=[]
 for root in ('piper','kitten'):
  train.extend([eligible[root][int(i)]for i in rng.choice(len(eligible[root]),n,replace=False)])
 print('eligible', {k:len(v)for k,v in eligible.items()},'selected',len(train),flush=True)
 groups=train
 # Fresh equal-length one-phone panels; separate content and Piper voices, Kitten only Eleanor held.
 if sha(A/'piper.onnx')!='10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195' or sha(A/'piper.json')!='b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3':raise ValueError('Piper SHA')
 v=J(B/'model-blobs.json');mp=B/'kitten_tts_2_pico_en.onnx';meta={r['rfilename']:r for r in v['siblings']}
 if v['sha']!='a5632deac7d92f6178db814d933eba746a97f2dc'or sha(mp)!=meta[mp.name]['lfs']['sha256']:raise ValueError('Kitten SHA')
 O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 M=ort.InferenceSession(str(mp),O,providers=['CPUExecutionProvider']);voice=np.load(B/'voices_en.npz')['eleanor'];PV=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'));PM=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider']);PB=ort.InferenceSession(str(A/'piper.onnx'),O,providers=['CPUExecutionProvider']);parity=[]
 for family,(w0,w1,p0,p1) in enumerate(F):
  if sum(x!=y for x,y in zip(p0.split(),p1.split()))!=1 or len(p0.split())!=len(p1.split()):raise ValueError('minimal')
  split='CAL'if family<6 else 'LOCKED';sid=631 if family<6 else 633
  carriers=[('say','S EY1','again','AH0 G EH1 N'),('now tell','N AW1|T EH1 L','once','W AH1 N S')]if split=='CAL'else [('please say','P L IY1 Z|S EY1','slowly','S L OW1 L IY0'),('repeat','R IH0 P IY1 T','now','N AW1')]
  for carrier,(pre,ph,post,postph)in enumerate(carriers):
   for root in ('piper','kitten'):
    xx=[];sp=[];q=[]
    for body,p in ((w0,p0),(w1,p1)):
     parts=[u.split()for u in ph.split('|')]+[p.split(),postph.split()];bi=len(ph.split('|'));phrase=f'{pre} {body} {post}.'
     if root=='kitten':
      ids,_,sym=encode(parts,VOC);x,ds=M.run(None,dict(input_ids=ids,style=style_row(voice,ids),speed=np.array([1.],np.float32)));hop=600;ratio=2/3;up,down=2,3;source='kitten-eleanor';ids=ids[0].tolist()
     else:
      s=PV.phonemize(phrase.capitalize());assert len(s)==1;s=s[0];sym=''.join(s);ids=PV.phonemes_to_ids(s);inp=np.array([ids],np.int64);args=dict(input=inp,input_lengths=np.array([len(ids)],np.int64),scales=np.array([0.,1.,0.],np.float32),sid=np.array([sid],np.int64));x,ds=PM.run(None,args);raw=PB.run(None,args)[0];assert x.shape==raw.shape and np.max(abs(x-raw))<1e-5;parity.append(float(np.max(abs(x-raw))));hop=256;ratio=320/441;up,down=320,441;source='piper-'+str(sid)
     y=np.clip(np.rint(resample_poly(x.reshape(-1).astype(float)*.75*32768,up,down)),-32768,32767).astype(np.int16);r=dict(parts=parts,body_index=bi,symbols=sym,ids=ids,duration=ds.reshape(-1).tolist(),hop=hop,ratio=ratio);s0,q0=bodyspan(root,r);xx.append(y);sp.append(s0);q.append(q0)
    groups.append(dict(split=split,root=root,source=source,family=family,words=[w0,w1],qs=[[x.rstrip('012')for x in p.split()]for p in (p0,p1)],x=xx,spans=sp,qualified=q,source_folder='fresh',carrier=carrier))
  print('rendered',family,flush=True)
 rows=[];pcm={};stats=collections.Counter()
 for i,g in enumerate(groups):
  xx=g.pop('x');L=max(map(len,xx))+6400;raw=[np.pad(x.astype(float),(3200,L-3200-len(x)))for x in xx];sp=[[a+3200,b+3200]for a,b in g['spans']];noise={}
  for cond,snr in [('white5',5),('white10',10)]:
   if g['split']!='TRAIN'and cond=='white10':continue
   w=np.random.default_rng(np.random.SeedSequence([1347,i,snr])).normal(size=L);w*=np.sqrt(np.mean(np.stack(raw)[:,3200:-3200]**2)*10**(-snr/10)/np.mean(w[3200:-3200]**2));noise[cond]=w
  gain=min(1.,32100/max(np.max(abs(x+u))for x in raw for u in (0,*noise.values())));end=min(L//160,int(np.ceil((max(x[1]for x in sp)+2560)/160)));early=max(0,int((min(x[0]for x in sp)-2560)//160))
  for cond,u in [('clean',0),*noise.items()]:
   for role,x in enumerate(raw):
    y=np.rint((x+u)*gain).astype(np.int16);k=f'{g["split"]}|{i}|{role}|{cond}';pcm[k]=y;rows.append(dict(g,pair=i,key=k,role=role,condition=cond,span=sp[role],common_end=end,common_early=early,pcm_sha=H(y),samples=L,noise_sha=None if cond=='clean'else H(u),gain=gain));stats[g['split']+'|'+g['root']+'|'+cond]+=1
 fp=P/'audio.npz';np.savez_compressed(fp,**pcm);(P/'manifest.json').write_text(json.dumps(dict(rows=rows,families=F,train_pairs=len(train),eligible={k:len(v)for k,v in eligible.items()},audio_sha=sha(fp),stats=stats,piper_parity=max(parity)),separators=(',',':'))+'\n');print(stats,flush=True)
if __name__=='__main__':main()
