"""Registered factorial coverage diagnostic. No fitting; no product claim."""
from pathlib import Path
import sys,json,collections,numpy as np,hashlib
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def norm(q):return tuple(x.rstrip('012')for x in q)
def main():
 d=J(P/'check-manifest.json');sel=J(P/'check-selection.json');obs=J(P/'observer-receipt.json');std=J(P/'student-receipt.json');assert std['trace_sha']==sha(P/'student-trace.npz') and d['selection_sha']==sha(P/'check-selection.json')
 # Validate independent lexical/path board against all recent lexical boards + TRAIN.
 old=J(R/'v1352_local_phone/manifest.json');words={w for r in old['rows']for w in r['words']};paths={norm(q)for r in old['rows']for q in r['qs']}
 for v in ('v1355_segmental','v1356_ownership','v1357_rerank','v1358_partition','v1360_adaptive'):
  for r in J(R/v/'check-selection.json')['families']:words.update(r['words']);paths.update(norm(q)for q in r['phones'])
 nw={w for r in sel['families']for w in r['words']};nq={norm(q)for r in sel['families']for q in r['phones']}
 assert len(nw)==len(nq)==12 and not words&nw and not paths&nq
 O={r['key']:r for r in obs['rows']};S={r['key']:r for r in std['body']};D={r['pcm_key']:r for r in d['rows']};assert len(D)==len(O)==len(S)==192 and set(D)==set(O)==set(S)
 B={};cells=collections.defaultdict(collections.Counter);pair_rows=collections.defaultdict(dict);dirs=collections.defaultdict(collections.Counter)
 for key,r in D.items():
  z=S[key];o=O[key];assert z['pcm_sha']==o['pcm_sha']==r['pcm_sha'];c=(r['root'],r['voice'],r['carrier'],r['condition']);cells[c]['rows']+=1;cells[c]['qualified']+=int(r['qualified'])
  l=z['local'];b=z['body'];v=dict(observer=bool(o['expected_only']),local=None if l is None else l['margin']>0,local_argmax=None if l is None else l['argmax'],body=None if b is None else b['raw']>b['foil'],body_open=None if b is None else b['raw']>max(b['foil'],b['other']),body_absolute=None if b is None else b['conditional']>=np.log(.2) and b['raw']>max(b['foil'],b['other']))
  for k,ok in v.items():
   cells[c][k+'_supported']+=int(ok is not None);cells[c][k+'_correct']+=int(bool(ok))
  pair_rows[(r['root'],r['voice'],r['carrier'],r['condition'],r['family'])][r['role']]=v
 assert len(pair_rows)==96 and all(set(v)=={0,1}for v in pair_rows.values())
 for k,v in pair_rows.items():
  c=k[:4];cells[c]['pairs']+=1
  for metric in v[0]:
   valid=all(v[i][metric]is not None for i in (0,1));b=valid and all(v[i][metric]for i in (0,1));cells[c][metric+'_pair_supported']+=int(valid);cells[c][metric+'_pair_both']+=int(b);B[k,metric]=bool(b)if valid else None
 # Same root and family comparison, paired axis flips with other coordinates fixed.
 flips={}
 for co in ('clean','white5'):
  for metric in ('observer','local','body','body_open','body_absolute'):
   for axis in ('voice','carrier','root_indexed'):
    counter=collections.Counter();diff=[]
    for root in ('piper','kitten'):
     for voice in (0,1):
      for carrier in (0,1):
       if axis=='voice' and voice!=0 or axis=='carrier' and carrier!=0 or axis=='root_indexed' and root!='piper':continue
       k0=(root,voice,carrier,co)
       k1=(root,1-voice,carrier,co)if axis=='voice'else (root,voice,1-carrier,co)if axis=='carrier'else('kitten',voice,carrier,co)
       for family in range(6):
        a,b=B[k0+(family,),metric],B[k1+(family,),metric];counter['pairs']+=1
        if a is None or b is None:counter['unsupported']+=1;continue
        counter['both' if a and b else 'lost' if a else 'gained' if b else 'neither']+=1
    flips[co+'|'+metric+'|'+axis]=dict(counter)
 streams=std['streams'];Z=np.load(P/'student-trace.npz');A=collections.defaultdict(collections.Counter);seconds=0.
 for k,r in streams.items():
  seconds+=r['seconds'];assert len(r['intents'])==6
  for mode,c in r['events'].items():
   for th,v in c.items():
    x=Z[k+'|'+mode];e=Z[k+'|ends'];ev=callbacks(x,e,r['keys'],np.log(float(th)));a=match(ev,r['intents']);assert dict(a)==v
    A[mode+'|'+th].update(a)
 out=dict(scope='six fresh ordinary minimal-pair families, two roots, voice nested in root, full 2x2 voice/carrier, shared family noise seed but per-pair amplitude/length differs; no truth or fitting',fresh_words=len(nw),fresh_paths=len(nq),student_sha=std['model_sha'],teacher_forwards=obs['actual'],student_body_forwards=std['body_forwards'],student_stream_forwards=len(streams),seconds=seconds,shared_partitions=std['shared_partitions'],cell={'|'.join(map(str,k)):v for k,v in cells.items()},paired_axis=flips,stream_aggregate=A,streams={k:r['events']for k,r in streams.items()},decision='DIAGNOSTIC_ONLY')
 (P/'public-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print('factorial',len(cells),len(pair_rows),'streams',len(streams),seconds,flush=True)
 for co in ('clean','white5'):
  for metric in ('observer','local','body','body_open','body_absolute'):
   print(co,metric,[(x,flips[co+'|'+metric+'|'+x])for x in ('voice','carrier','root_indexed')],flush=True)
 print('events',A,flush=True)
if __name__=='__main__':main()
