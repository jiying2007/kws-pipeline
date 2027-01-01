"""Pair geometry/noise/active query coverage audit.
TRAIN only qualified native pair; every held waveform remains in denominator."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
from render import C
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
PHONES=set('AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split())
def norm(q):return tuple(x.rstrip('012')for x in q)
def grams(q,n):return {q[i:i+n]for i in range(len(q)-n+1)}
def main():
 sel=J(P/'selection.json');rows=[];pcm={};stats=collections.defaultdict(collections.Counter);counts=collections.Counter();root_counts=collections.defaultdict(collections.Counter);carrier_phone_counts=collections.defaultdict(collections.Counter);root_qpaths=collections.defaultdict(set);qpaths=set();carrier_counts=collections.Counter();voice_counts=collections.Counter();overlap=collections.defaultdict(set);pair=0
 for root in ('piper','kitten'):
  a=P/(root+'-renders.npz');m=J(P/(root+'-renders.json'))
  if sha(a)!=m['archive_sha']or sha(P/'selection.json')!=m['selection_sha']:raise ValueError('asset identity')
  Z=np.load(a);g=collections.defaultdict(dict)
  for r in m['rows']:
   k=r['split'],r['family'],r['root'],r['source'],r['carrier']
   if r['role']in g[k]:raise ValueError('duplicate')
   g[k][r['role']]=r
  for k,rr in g.items():
   if set(rr)!={0,1}:raise ValueError('pair')
   r=rr[0];split=r['split'];flag=all(x['native_qualified']and x['nominal_span'] is not None for x in rr.values());grp=stats[split+'|'+root];grp['pairs']+=1;grp['native_pair_qualified']+=int(flag)
   raw=[]
   for i in (0,1):
    y=Z[rr[i]['key']]
    if H(y)!=rr[i]['pcm_sha']or len(y)!=rr[i]['samples']:raise ValueError('PCM')
    raw.append(y);overlap[split].add(H(y))
   L=max(map(len,raw))+6400;x=[np.pad(y.astype(float),(3200,L-3200-len(y)))for y in raw]
   s=[None if rr[i]['nominal_span'] is None else [int(rr[i]['nominal_span'][0])+3200,int(np.ceil(rr[i]['nominal_span'][1]))+3200]for i in (0,1)]
   end=int(np.ceil(max(t[1]for t in s if t is not None)/160))+4 if all(t is not None for t in s)else L//160
   end=min(L//160,end)
   rng=np.random.default_rng(np.random.SeedSequence([1350,pair]));n=rng.normal(size=L);n*=np.sqrt(np.mean(np.stack(x)**2)/10**.5/np.mean(n*n));gain=min(1.,32100/max(np.max(abs(z+v))for z in x for v in (0,n)))
   for role in (0,1):
    for cond,noise in [('clean',0),('white5',n)]:
     y=np.rint((x[role]+noise)*gain).astype(np.int16);key=f'{pair}|{cond}|{role}';pcm[key]=y
     rows.append(dict(rr[role],key=key,pair=pair,condition=cond,span=s[role],common_end=end,admitted_train=split=='TRAIN' and flag,raw_pcm_sha=rr[role]['pcm_sha'],pcm_sha=H(y),samples=L,noise_sha=None if cond=='clean'else H(n),gain=gain))
     grp['views']+=1;grp['rails']+=int(np.any(abs(y.astype(np.int32))>=32767))
   if split=='TRAIN'and flag:
    for q in r['qs']:
     v=norm(q);counts.update(v);qpaths.add(v);root_counts[root].update(v);root_qpaths[root].add(v)
    _,pp,_,po=C[split][r['carrier']];carrier_phone_counts[root].update(norm(pp.replace('|',' ').split()+po.split()))
    carrier_counts[root+'|'+str(r['carrier'])]+=1;voice_counts[root+'|'+r['source']]+=1
   pair+=1
 if set(counts)!=PHONES:raise ValueError(('missing realized query',sorted(PHONES-set(counts))))
 for x,vs in overlap.items():
  for y,ws in overlap.items():
   if x!=y and vs&ws:raise ValueError('split PCM overlap')
 ug=[set().union(*(grams(q,n)for q in qpaths))for n in (1,2,3)]
 held=collections.defaultdict(collections.Counter)
 for r in rows:
  if r['split']=='TRAIN'or r['condition']!='clean':continue
  q=norm(r['qs'][r['role']]);k=r['split']+'|'+r['stratum'];c=held[k];c['rows']+=1
  c['all_phones']+=int(grams(q,1)<=ug[0]);c['all_bigrams']+=int(grams(q,2)<=ug[1]);c['all_trigrams']+=int(grams(q,3)<=ug[2]);c['nominal_qualified']+=int(r['native_qualified'])
  if grams(q,1)-ug[0]or grams(q,2)-ug[1]or (r['stratum']=='covered_trigram')!=(grams(q,3)<=ug[2]):raise ValueError(('realized coverage',k,q))
 fp=P/'audio.npz';np.savez_compressed(fp,**pcm)
 out=dict(scope='Native matched labels only TRAIN; held never deleted. Dictionary/nominal labels not acoustic truth.',selection_sha=sha(P/'selection.json'),audio_sha=sha(fp),stats=stats,admitted_query_phone_counts=counts,admitted_query_gram_counts={str(i+1):len(g)for i,g in enumerate(ug)},carriers=carrier_counts,carrier_phone_counts=carrier_phone_counts,positive_query_counts_by_root=root_counts,query_gram_counts_by_root={r:{str(n):len(set().union(*(grams(q,n)for q in qs)))for n in (1,2,3)}for r,qs in root_qpaths.items()},voices=voice_counts,held_coverage=held,rows=rows)
 (P/'manifest.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
 agg={k:v for k,v in out.items()if k!='rows'};(P/'coverage-aggregate.json').write_text(json.dumps(agg,indent=2)+'\n');print(agg,flush=True)
if __name__=='__main__':main()
