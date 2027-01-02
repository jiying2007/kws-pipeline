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
 for base in (R/'v1362_sequence/train',R/'v1362_sequence/check',R/'v1364_admission/train',R/'v1364_admission/train2',R/'v1365_margin/check',R/'v1366_normalized/check',R/'v1372_floor/check'):
  for r in J(base/'check-selection.json')['families']:prior.update(r['words']);paths.update(norm(q)for q in r['phones'])
 for r in J(R/"v1373_factorial/selection.json")["families"]:prior.update(r["words"]);paths.update(norm(q)for q in r["phones"])
 for r in J(R/"v1375_context/selection.json")["families"]:prior.update(r["words"]);paths.update(norm(q)for q in r["phones"])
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
 # Complete factorial, 2 per TRAIN cell, one per CAL and LOCKED cell.
 import itertools
 selected=[];seen=set();crit=collections.Counter();used=set();splits={}
 templates={
 'initial':{'CAL_familiar':[('', 'comes last')],'CAL_novel':[('', 'looks right')],'LOCKED_familiar':[('', 'comes later')],'LOCKED_novel':[('', 'feels strange')]},
 'medial':{'CAL_familiar':[('speak','tonight')],'CAL_novel':[('show','me')],'LOCKED_familiar':[('spell','soon')],'LOCKED_novel':[('try','again')]},
 'final':{'CAL_familiar':[('now spell','')],'CAL_novel':[('we heard','')],'LOCKED_familiar':[('then say','')],'LOCKED_novel':[('you chose','')]}}
 def phones(text):return [D[w][0]for w in text.split()]
 def pack(pre,post):return dict(pre=pre,post=post,pre_phones=phones(pre),post_phones=phones(post))
 templates={p:{a:[pack(*t)for t in z]for a,z in v.items()}for p,v in templates.items()}
 def flatten(parts):return tuple(x for q in parts for x in q)
 carriers=[(flatten(t['pre_phones']),flatten(t['post_phones']))for p,v in templates.items()for a,z in v.items()for t in z]
 def valid(qs):
  bank={norm(q):(i,j)for i,p in enumerate(qs)if p['intent']for j,q in enumerate(p['phones'])}
  if len(bank)!=2*sum(p['intent']for p in qs):return False
  for i,p in enumerate(qs):
   for j,q in enumerate(p['phones']):
    for a,b in carriers:
     pre=norm(a);seq=pre+norm(q)+norm(b)
     for v,k in bank.items():
      hit=[h for h in range(len(seq)-len(v)+1)if seq[h:h+len(v)]==v]
      if hit!=([len(pre)]if k==(i,j)else []):return False
  return True
 cells=list(itertools.product(('onset','medial','final'),(True,False),(True,False)))
 for split,n in [('CAL',1),('LOCKED',1)]:
  ss=[]
  for rep in range(n):
   for pos,short,intent in cells:
    eligible=[p for p in candidates if p['position_class']==pos and (len(p['phones'][0])<=4)==short and not used.intersection(p['words'])]
    def score(p):
     qs=[norm(q)for q in p['phones']];ph=set(qs[0]+qs[1]);cp=[q[p['position']]for q in qs]
     return (20*len(ph-seen)+4*sum(max(0,2-crit[x])for x in cp)+p['freq'])/(1+.12*len(qs[0]))
    eligible=sorted(eligible,key=lambda p:(score(p),tuple(p['words'])),reverse=True)
    chosen=next((p for p in eligible if valid(ss+[dict(p,intent=intent)])),None)
    if chosen is None:raise ValueError(('no candidate',split,pos,short,intent))
    phrase_pos=('initial','medial','final')[(len(ss)+rep)%3];p=dict(chosen,intent=intent,split=split,cell=[pos,short,intent],phrase_pos=phrase_pos,contexts=[dict(templates[phrase_pos][split+'_'+a][0],panel=a)for a in ('familiar','novel')])
    selected.append(p);ss.append(p);used.update(p['words']);qs=[norm(q)for q in p['phones']];seen.update(qs[0]+qs[1]);crit.update(q[p['position']]for q in qs)
  assert collections.Counter(tuple(p['cell'])for p in ss)=={c:n for c in cells}
  splits[split]=len(ss)
 out=dict(scope='Fresh predeclared full factorial, no prior lexical/query path overlap, no target/human training',families=selected,splits=splits,phones=sorted(seen),critical_counts=dict(crit),historical_excluded=len(prior),prior_paths=len(paths),templates=templates)
 (P/'selection.json').write_text(json.dumps(out,indent=2)+'\n')
 print(splits,len(seen),len(crit),len(prior),len(paths),flush=True)
if __name__=='__main__':main()
