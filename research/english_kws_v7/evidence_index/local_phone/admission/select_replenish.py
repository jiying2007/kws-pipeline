"""Fresh ordinary minimal-pair CHECK, frozen before training. No previous query paths."""
from pathlib import Path
import sys,json,re,collections
import cmudict,wordfreq
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1350_query_coverage'))
from coverage_select import OLD,PHONES,norm,grams
J=lambda p:json.loads(p.read_text())
def main():
 previous=J(R/'v1350_query_coverage/selection.json');prior=set(OLD);paths=set()
 for r in previous['train']+[x for v in previous['held'].values()for x in v]:
  prior.update(r['words']);paths.update(norm(q)for q in r['phones'])
 for r in J(R/'v1348_owned_body/manifest.json')['rows']:prior.update(r['words']);paths.update(norm(q)for q in r['qs'])
 for r in J(R/'v1352_local_phone/manifest.json')['rows']:
  prior.update(r['words']);paths.update(norm(q)for q in r['qs'])
 for r in J(R/'v1355_segmental/check-selection.json')['families']:
  prior.update(r['words']);paths.update(norm(q)for q in r['phones'])
 for r in J(R/'v1356_ownership/check-selection.json')['families']:
  prior.update(r['words']);paths.update(norm(q)for q in r['phones'])
 for r in J(R/"v1357_rerank/check-selection.json")["families"]:
  prior.update(r["words"]);paths.update(norm(q)for q in r["phones"])
 for r in J(R/"v1358_partition/check-selection.json")["families"]:prior.update(r["words"]);paths.update(norm(q)for q in r["phones"])
 for r in J(R/"v1360_adaptive/check-selection.json")["families"]:prior.update(r["words"]);paths.update(norm(q)for q in r["phones"])
 for r in J(R/"v1361_factorial/check-selection.json")["families"]:prior.update(r["words"]);paths.update(norm(q)for q in r["phones"])
 for split in ('train','check'):
  for r in J(R/'v1362_sequence'/split/'check-selection.json')['families']:prior.update(r['words']);paths.update(norm(q)for q in r['phones'])
 for r in J(P/"train/check-selection.json")["families"]:prior.update(r["words"]);paths.update(norm(q)for q in r["phones"])
 D=cmudict.dict();hom=collections.defaultdict(set)
 for w,qs in D.items():
  for q in qs:hom[norm(q)].add(w)
 words={};freq={}
 for w,qs in D.items():
  if w in prior or len(qs)!=1 or not re.fullmatch('[a-z]{3,13}',w)or not 3<=len(qs[0])<=8:continue
  q=norm(qs[0])
  if q in paths or len(hom[q])!=1 or not set(q)<=PHONES:continue
  f=wordfreq.zipf_frequency(w,'en')
  if f>=3.5:words[w]=qs[0];freq[w]=f
 b=collections.defaultdict(list)
 for w,q in words.items():
  q=norm(q)
  for i in range(len(q)):b[q[:i]+('*',)+q[i+1:]].append(w)
 pp=set()
 for vs in b.values():
  for i,a in enumerate(vs):
   for t in vs[i+1:]:
    if norm(words[a])!=norm(words[t]):pp.add(tuple(sorted((a,t))))
 candidates=[]
 for a,b in sorted(pp):
  qa,qb=words[a],words[b];na,nb=norm(qa),norm(qb);ix=[i for i,(x,y)in enumerate(zip(na,nb))if x!=y]
  if len(ix)!=1:raise ValueError('contrast')
  k=ix[0];pos='onset'if k==0 else'final'if k==len(na)-1 else'medial'
  candidates.append(dict(words=[a,b],phones=[qa,qb],position=k,position_class=pos,freq=min(freq[a],freq[b])))
 # Balanced onset/medial/final with broad phone coverage, not derived from audio.
 selected=[];seen=set();crit=collections.Counter();used=set()
 carriers=[('S EY1','T W AY1 S'),('P R AH0 N AW1 N S','JH EH1 N T L IY0')]
 # Actual native G2P preflight with dummy unit durations; only pronunciation/ID alignment, not audio synthesis.
 from piper_tts import PiperVoice
 sys.path.insert(0,str(R/'v1347_reciprocal'))
 from piper_marks import native_marks
 A=R/'v1317_new_roots/assets/piper';V=PiperVoice.load(str(A/'piper.onnx'),config_path=str(A/'piper.json'));inv=J(A/'piper.json')['phoneme_id_map'];cache={};counts=collections.Counter()
 def preflight(w,q):
  if w in cache:return cache[w]
  import numpy as np
  counts['words_checked']+=1;good=True
  for (pre,post),(pp,po) in zip((('say','twice'),('pronounce','gently')),carriers):
   s=V.phonemize(f'{pre} {w} {post}.'.capitalize());
   if len(s)!=1:good=False;break
   ii=V.phonemes_to_ids(s[0]);parts=[pp.split(),q,po.split()]
   try: _,_,qual,_=native_marks(parts,''.join(s[0]),ii,np.ones(len(ii)),inv,256,320/441);good=good and qual[1]
   except ValueError:good=False
   if not good:break
  cache[w]=bool(good);counts['pass' if good else 'fail']+=1;return bool(good)
 def valid(qs):
  bank={norm(q):(i,j)for i,p in enumerate(qs)if p['intent']for j,q in enumerate(p['phones'])}
  if len(bank)!=2*sum(p['intent']for p in qs):return False
  for i,p in enumerate(qs):
   for j,q in enumerate(p['phones']):
    for a,b in carriers:
     pre=norm(a.split());seq=pre+norm(q)+norm(b.split())
     for v,k in bank.items():
      hit=[h for h in range(len(seq)-len(v)+1)if seq[h:h+len(v)]==v]
      if hit!=([len(pre)]if k==(i,j)else []):return False
  return True
 for i in range(6):
  pos=('onset','medial','final')[i%3];short=(i//3)%2==0;eligible=[p for p in candidates if p['position_class']==pos and (len(p['phones'][0])==3)==short and not used.intersection(p['words'])]
  def score(p):
   qs=[norm(q)for q in p['phones']];ph=set(qs[0]+qs[1]);cp=[q[p['position']]for q in qs]
   return (10*p['freq']+1.5*len(ph-seen)+sum(max(0,2-crit[x])for x in cp))/(1+.02*len(qs[0]))
  eligible=[p for p in eligible if valid(selected+[dict(p,intent=True)])]
  eligible.sort(key=lambda p:(score(p),tuple(p['words'])),reverse=True)
  p=next(p for p in eligible if all(preflight(w,q)for w,q in zip(p['words'],p['phones'])));p['intent']=True;selected.append(p);used.update(p['words']);qs=[norm(q)for q in p['phones']];seen.update(qs[0]+qs[1]);crit.update(q[p['position']]for q in qs)
 out=dict(scope='Predeclared independent CHECK only, no prior lexical/query path overlap; native duration labels are not human truth',families=selected,phones=sorted(seen),critical_counts=dict(crit),historical_excluded=len(prior),prior_paths=len(paths))
 dest=P/'train2';dest.mkdir(exist_ok=True);(dest/'check-selection.json').write_text(json.dumps(dict(out,families=selected,scope='TRAIN-only frequency-prioritized replenishment, same strata; native G2P only',native_preflight_counts=counts),indent=2)+'\n')
 (P/'preflight2-receipt.json').write_text(json.dumps(dict(scope='native G2P with dummy durations, not waveform or acoustic admission',counts=counts,attempts=cache),indent=2)+'\n')
 print('fresh CHECK',len(selected),'families, phones',len(seen),'critical',len(crit),flush=True)
if __name__=='__main__':main()
