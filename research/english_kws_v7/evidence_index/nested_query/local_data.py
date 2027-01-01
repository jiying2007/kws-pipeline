"""Native Kitten group durations as uncertain supervision, no target or human audio."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path[:0]=[str(R/'v1310_kitten'),str(R/'v1337_joint_word')]
from native import encode,style_row
from features import extract
from local_model import PHONES
from scipy.signal import resample_poly
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
# Fresh ordinary word panel, balanced suffix relation x following onset x carrier.
F=[('dock','docked','D AA1 K','T','today','T AH0 D EY1'),('call','called','K AO1 L','D','down','D AW1 N'),('pack','packs','P AE1 K','S','soon','S UW1 N'),('name','names','N EY1 M','Z','zero','Z IH1 R OW0'),('mend','mended','M EH1 N D','IH0 D','inside','IH0 N S AY1 D'),('kiss','kisses','K IH1 S','IH0 Z','inside','IH0 N S AY1 D')]
A=R/'v1310_kitten/assets';VOC=J(A/'vocab.json')
def marks(parts,ds,ids_expected):
 ids,groups,symbol=encode(parts,VOC);assert ids[0].tolist()==ids_expected;d=np.asarray(ds,float);assert d.shape==(ids.shape[1],)and np.isfinite(d).all()and (d>=0).all();c=np.r_[0,np.cumsum(d)*400];flat=[x for pp in parts for x in pp];return [(float(c[a]),float(c[b]),PHONES.index(p.rstrip('012')))for p,(a,b)in zip(flat,groups)]
def targets(m,n,width):
 # prediction label time = current available sample minus 40ms; train hard or uncertain 40ms support.
 centers=(np.arange(n)+1)*160-640;Y=np.zeros((n,40),np.float32)
 for a,b,c in m:
  if width: w=np.maximum(0,np.minimum(centers+width/2,b)-np.maximum(centers-width/2,a))/width
  else:w=((centers>=a)&(centers<b)).astype(float)
  Y[:,c]+=w
 Y[:,39]=np.maximum(0,1-Y[:,:39].sum(1));Y/=Y.sum(1,keepdims=True);return Y

def main():
 import onnxruntime as ort
 v=J(A/'model-blobs.json');assert v['sha']=='a5632deac7d92f6178db814d933eba746a97f2dc';meta={r['rfilename']:r for r in v['siblings']};m=A/'kitten_tts_2_pico_en.onnx';assert sha(m)==meta[m.name]['lfs']['sha256']
 X={};pcm={};rows=[];train_words=set();rng=np.random.default_rng(1339001)
 def add(key,split,source,parts,body,bi,marks0,x,condition,fam=None,role=None,onset=None,carrier=None):
  m2=[(a+3200,b+3200,c)for a,b,c in marks0]; y=np.pad(x.astype(float),(3200,3200));
  if condition!='clean':
   u=np.random.default_rng(np.random.SeedSequence([1339,int(hashlib.sha256(key.encode()).hexdigest()[:8],16)])).normal(size=len(y));u*=np.sqrt(np.mean(y[3200:-3200]**2)*10**(-float(condition[5:])/10)/np.mean(u[3200:-3200]**2));y+=u
  y=np.rint(y*min(1.,32100/max(1.,np.max(abs(y))))).astype(np.int16);assert np.max(abs(y.astype(int)))<32767
  feat=extract(y);i0=sum(len(p)for p in parts[:bi]);i1=i0+len(parts[bi]);span=[m2[i0][0],m2[i1-1][1]];rows.append(dict(key=key,split=split,source=source,parts=parts,body=body,body_index=bi,marks=m2,body_span=span,condition=condition,family=fam,role=role,onset=onset,carrier=carrier,feature_sha=H(feat),pcm_sha=H(y),frames=len(feat)));X[key]=feat;pcm[key]=y
 for folder in ('v1326_broad_phone','v1327_context_diversity','v1335_juncture','v1336_causal_aux'):
  W=R/folder;d=J(W/'kitten-renders.json');fp=W/'kitten-renders.npz';assert sha(fp)==d['archive_sha'];z=np.load(fp)
  for r in d['rows']:
   if r['source']=='kitten-eleanor':continue
   x=z[r['key']];assert H(x)==r['sha'];mm=marks(r['parts'],r['duration'],r['ids']);assert mm[-1][1]<=len(x)+1
   train_words.add(r['body']);
   for cond in ('clean','white5','white10'):add(folder+'|'+r['key']+'|'+cond,'TRAIN',r['source'],r['parts'],r['body'],r['body_index'],mm,x,cond)
 assert not train_words&{w for f in F for w in f[:2]},train_words&{w for f in F for w in f[:2]}
 O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;M=ort.InferenceSession(str(m),O,providers=['CPUExecutionProvider']);voice=np.load(A/'voices_en.npz')['eleanor']
 for family,(base,ext,ph,suf,follow,fph) in enumerate(F):
  for carrier,(pre,post) in enumerate([('P L IY1 Z','S L OW1 L IY0'),('K UH1 D Y UW1','AH0 G EH1 N')]):
   for onset,following in enumerate(['OW1 V ER0',fph]):
    for role,body in enumerate([base,ext]):
     parts=[pre.split(),(ph+(' '+suf if role else '')).split(),following.split(),post.split()];ids,_,_=encode(parts,VOC);x,d=M.run(None,dict(input_ids=ids,style=style_row(voice,ids),speed=np.array([1.],np.float32)));x=x.reshape(-1);d=d.reshape(-1);x=np.clip(np.rint(resample_poly(x.astype(float)*.75*32768,2,3)),-32768,32767).astype(np.int16);mm=marks(parts,d,ids[0].tolist());assert mm[-1][1]<=len(x)+1
     for cond in ('clean','white5'):add(f'CHECK|{family}|{carrier}|{onset}|{role}|{cond}','CHECK','kitten-eleanor',parts,body,1,mm,x,cond,family,role,onset,carrier)
  print('rendered family',family,flush=True)
 assert len([r for r in rows if r['split']=='CHECK'])==96 and not set(r['pcm_sha']for r in rows if r['split']=='TRAIN')&set(r['pcm_sha']for r in rows if r['split']=='CHECK')
 z=np.concatenate([X[r['key']]for r in rows if r['split']=='TRAIN']);np.savez_compressed(P/'local-features.npz',**X);np.savez_compressed(P/'local-check-audio.npz',**{r['key']:pcm[r['key']]for r in rows if r['split']=='CHECK'})
 (P/'local-manifest.json').write_text(json.dumps(dict(rows=rows,mean=z.mean(0).tolist(),std=z.std(0).tolist(),feature_archive_sha=sha(P/'local-features.npz'),check_audio_sha=sha(P/'local-check-audio.npz'),families=F),separators=(',',':'))+'\n');print('train',sum(r['split']=='TRAIN'for r in rows),len(z),'check',96,flush=True)
if __name__=='__main__':main()
