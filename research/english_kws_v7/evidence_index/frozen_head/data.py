"""Matched content, multiple native roots; no target audio or human recordings."""
import sys,json,hashlib,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent
sys.path[:0]=[str(R/'v1339_nested_query'),str(R/'v1310_kitten'),str(R/'v1337_joint_word'),str(R/'v1319_lexical/deps')]
from local_data import marks as kitten_marks,sha,H
from native import encode,style_row
from features import extract
from piper_marks import native_marks
from scipy.signal import resample_poly
J=lambda p:json.load(open(p))
A=R/'v1317_new_roots/assets/piper';B=R/'v1310_kitten/assets';cfg=J(A/'piper.json');INV=cfg['phoneme_id_map'];VOC=J(B/'vocab.json')
F=[('plow','plows','P L AW1','Z','zero','Z IH1 R OW0'),('skate','skated','S K EY1 T','IH0 D','inside','IH0 N S AY1 D'),('sail','sailed','S EY1 L','D','down','D AW1 N'),('drape','drapes','D R EY1 P','S','soon','S UW1 N'),('rinse','rinses','R IH1 N S','IH0 Z','inside','IH0 N S AY1 D'),('bake','baked','B EY1 K','T','today','T AH0 D EY1'),('float','floats','F L OW1 T','S','soon','S UW1 N'),('scoot','scooted','S K UW1 T','IH0 D','inside','IH0 N S AY1 D'),('hum','hummed','HH AH1 M','D','down','D AW1 N'),('mix','mixes','M IH1 K S','IH0 Z','inside','IH0 N S AY1 D'),('wipe','wiped','W AY1 P','T','today','T AH0 D EY1'),('climb','climbed','K L AY1 M','D','down','D AW1 N')]
def key(r):return json.dumps([r['parts'],r['body'],r['family'],r.get('carrier'),r.get('role'),r.get('onset')])
def maprow(root,r):
 if root=='piper':return native_marks(r['parts'],r['symbols'],r['ids'],r['duration'],INV,r['hop'],r['ratio'])
 m=kitten_marks(r['parts'],r['duration'],r['ids']);ws=[];k=0
 for pp in r['parts']:ws.append([m[k][0],m[k+len(pp)-1][1]]);k+=len(pp)
 return m,[],[True]*len(ws),ws

def main():
 import onnxruntime as ort
 from piper_tts import PiperVoice
 assert sha(A/'piper.onnx')=='10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195' and sha(A/'piper.json')=='b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3'
 v=J(B/'model-blobs.json');assert v['sha']=='a5632deac7d92f6178db814d933eba746a97f2dc';meta={r['rfilename']:r for r in v['siblings']};mp=B/'kitten_tts_2_pico_en.onnx';assert sha(mp)==meta[mp.name]['lfs']['sha256']
 X={};CP={};rows=[];stats=collections.defaultdict(collections.Counter);trainwords=set();sources={};pair=0
 def add(root,r,pcm,split,pair,cond):
  key0=f'{split}|{pair}|{root}|{cond}';mm,u,q,ws=maprow(root,r)
  # pad physical clock and preserve unmatched words as masked intervals
  mm=[(a+3200,b+3200,c)for a,b,c in mm];u=[(a+3200,b+3200)for a,b in u];ws=[[a+3200,b+3200]for a,b in ws]
  y=np.pad(pcm.astype(float),(3200,3200))
  if cond!='clean':
   rng=np.random.default_rng(np.random.SeedSequence([1346,pair,0 if cond=='white5' else 1]))
   w=rng.normal(size=len(y));w*=np.sqrt(np.mean(y[3200:-3200]**2)*10**(-float(cond[5:])/10)/np.mean(w[3200:-3200]**2));y+=w
  y=np.rint(y*min(1.,32100/max(1.,np.max(abs(y))))).astype(np.int16);assert np.max(abs(y.astype(int)))<32767
  f=extract(y);X[key0]=f;bi=r['body_index'];rows.append(dict(key=key0,split=split,pair=pair,root=root,source=r['source'],parts=r['parts'],body=r['body'],body_index=bi,family=r['family'],role=r['role'],onset=r.get('onset'),carrier=r.get('carrier'),marks=mm,unknown=u,qualified=q,body_span=ws[bi],condition=cond,frames=len(f),pcm_sha=H(y),feature_sha=H(f)))
  if cond=='clean':
   st=stats[split+'|'+root];st['origins']+=1;st['mapped_words']+=sum(q);st['all_words']+=len(q);st['mapped_bodies']+=int(q[bi]);st['mapped_phones']+=len(mm);st['all_phones']+=sum(map(len,r['parts']))
  if split!='TRAIN':CP[key0]=y
 prior=R/'v1345_feature_distill'
 old=J(prior/'manifest.json');oldf=prior/'features.npz'
 assert sha(oldf)==old['feature_sha'];z=np.load(oldf)
 rows=[r for r in old['rows'] if r['split']=='TRAIN']
 X={r['key']:z[r['key']]for r in rows}
 assert all(H(X[r['key']])==r['feature_sha']for r in rows)
 lookup={};pair=0
 for folder in ('v1326_broad_phone','v1327_context_diversity','v1335_juncture','v1336_causal_aux'):
  D={root:{key(r):r for r in J(R/folder/(root+'-renders.json'))['rows']if r['source']!='kitten-eleanor'}for root in ('piper','kitten')}
  for k in sorted(D['kitten']):
   for root in ('piper','kitten'):
    rr=D[root][k];lookup[pair,root]=(rr['body_index'],rr['parts'],rr['body'])
   pair+=1
 assert pair==296
 for r in rows:
  bi,pp,body=lookup[r['pair'],r['root']];assert pp==r['parts'] and body==r['body'];r['body_index']=bi
 pair=296;trainwords={r['body']for r in rows};sources=old['source_archives'];stats.update({k:collections.Counter(v)for k,v in old['stats'].items()if k.startswith('TRAIN')})
 assert not trainwords&{w for f in F for w in f[:2]}
 assert not {r['body']for r in old['rows']}&{w for f in F for w in f[:2]}
 O=ort.SessionOptions();O.intra_op_num_threads=2;O.inter_op_num_threads=1;O.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 M=ort.InferenceSession(str(mp),O,providers=['CPUExecutionProvider']);voice=np.load(B/'voices_en.npz')['eleanor'];PV=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'));PM=ort.InferenceSession(str(A/'marked.onnx'),O,providers=['CPUExecutionProvider']);PB=ort.InferenceSession(str(A/'piper.onnx'),O,providers=['CPUExecutionProvider']);parity=[]
 for family,(base,ext,ph,suf,follow,fph) in enumerate(F):
  split='CAL' if family<6 else 'LOCKED';sid=625 if family<6 else 627
  # Kitten has only one voice outside frozen TRAIN; CAL and LOCKED use distinct content/carriers, not disjoint Kitten voices.
  for carrier,(pre,preph,post,postph) in enumerate(([('just say','JH AH1 S T|S EY1','once','W AH1 N S'),('would you','W UH1 D|Y UW1','again','AH0 G EH1 N')] if split=='CAL' else [('please tell','P L IY1 Z|T EH1 L','now','N AW1'),('could we','K UH1 D|W IY1','slowly','S L OW1 L IY0')])):
   for onset,(fword,fphone) in enumerate([('over','OW1 V ER0'),(follow,fph)]):
    for role,body in enumerate([base,ext]):
     parts=[p.split()for p in preph.split('|')]+[(ph+(' '+suf if role else '')).split(),fphone.split(),postph.split()];bi=len(preph.split('|'));phrase=f'{pre} {body} {fword} {post}.'
     for root in ('piper','kitten'):
      if root=='kitten':
       ids,_,sym=encode(parts,VOC);x,d=M.run(None,dict(input_ids=ids,style=style_row(voice,ids),speed=np.array([1.],np.float32)));hop=600;ratio=2/3;up,down=2,3;source='kitten-eleanor';ids=ids[0].tolist()
      else:
       s=PV.phonemize(phrase.capitalize());assert len(s)==1;s=s[0];sym=''.join(s);ids=PV.phonemes_to_ids(s);inp=np.array([ids],np.int64);args=dict(input=inp,input_lengths=np.array([len(ids)],np.int64),scales=np.array([0.,1.,0.],np.float32),sid=np.array([sid],np.int64));x,d=PM.run(None,args);raw=PB.run(None,args)[0];assert x.shape==raw.shape and np.max(abs(x-raw))<1e-5;parity.append(float(np.max(abs(x-raw))));hop=256;ratio=320/441;up,down=320,441;source='piper-'+str(sid)
      pcm=np.clip(np.rint(resample_poly(x.reshape(-1).astype(float)*.75*32768,up,down)),-32768,32767).astype(np.int16);r=dict(parts=parts,body=body,body_index=bi,source=source,symbols=sym,ids=ids,duration=d.reshape(-1).tolist(),hop=hop,ratio=ratio,family=family,role=role,onset=onset,carrier=carrier)
      for cond in ('clean','white5'):add(root,r,pcm,split,pair,cond)
     pair+=1
  print('check family',family,flush=True)
 assert pair==392 and len(rows)==2160;assert not set(r['pcm_sha']for r in rows if r['split']=='TRAIN')&set(r['pcm_sha']for r in rows if r['split']!='TRAIN')
 for root in ('piper','kitten'):
  assert not {r['source']for r in rows if r['split']=='TRAIN'and r['root']==root}&{r['source']for r in rows if r['split']!='TRAIN'and r['root']==root}
 z=P/'features.npz';np.savez_compressed(z,**X);np.savez_compressed(P/'check-audio.npz',**CP)
 (P/'manifest.json').write_text(json.dumps(dict(rows=rows,families=F,feature_sha=sha(z),check_audio_sha=sha(P/'check-audio.npz'),source_archives=sources,stats=stats,piper_graph_parity_max=max(parity)),separators=(',',':'))+'\n');print(dict(stats),flush=True)
if __name__=='__main__':main()
