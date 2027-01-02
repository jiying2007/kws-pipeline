"""Fresh split isolation and exact active-callback sparse equivalence from actual traces."""
from pathlib import Path
import sys,json,collections,numpy as np,hashlib
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def norm(q):return tuple(x.rstrip('012')for x in q)
def main():
 arm=sys.argv[1];d=J(P/(arm+'-receipt.json'));m=J(P/'check-manifest.json');s=J(P/'check-selection.json');Z=np.load(P/(arm+'-trace.npz'));old=J(R/'v1352_local_phone/manifest.json')
 words={w for r in old['rows']for w in r['words']};paths={norm(q)for r in old['rows']for q in r['qs']}
 for v in ('v1355_segmental','v1356_ownership','v1357_rerank','v1358_partition'):
  for r in J(R/v/'check-selection.json')['families']:words.update(r['words']);paths.update(norm(q)for q in r['phones'])
 nw={w for r in s['families']for w in r['words']};np0={norm(q)for r in s['families']for q in r['phones']}
 if words&nw or paths&np0 or sha(P/'check-selection.json')!=m['selection_sha']or sha(P/(arm+'-trace.npz'))!=d['trace_sha']:raise ValueError('fresh split')
 full=0;ct=collections.Counter();parts=collections.Counter()
 for k,r in d['streams'].items():
  raw=Z[k+'|raw'];bg=Z[k+'|bg_phone'];bins=Z[k+'|raw_bin'];ends=Z[k+'|ends'];Q=r['queries'];keys=r['keys']
  if (bg>raw+1e-9).any():raise ValueError('upper')
  def num(v):
   total=0
   for u in sorted(set(map(len,Q))):
    ix=[i for i,q in enumerate(Q)if len(q)==u]
    for j in range(4):total+=int((v[:,ix]&(bins[:,ix]==j)).any(1).sum())
   return total
  full+=num(raw>-1e5)
  for th in (.1,.15,.2):
   v=raw>=np.log(th);b=np.where(v,bg,-1e6)
   if callbacks(bg,ends,keys,np.log(th))!=callbacks(b,ends,keys,np.log(th)):raise ValueError('sparse callbacks')
   ct[str(th)]+=1;parts[str(th)]+=num(v)
 if full!=d['shared_free_partitions']:raise ValueError('partition count')
 print('fresh words',len(nw),'paths',len(np0),'callback parity',dict(ct),'full shared partitions',full,'sparse',dict(parts))
 (P/(arm+'-sparse-aggregate.json')).write_text(json.dumps(dict(scope='actual full fresh trace callback equivalence; fixed-cut skipping only, no inferred scores below cut',checks=ct,full_shared_partitions=full,sparse_shared_partitions=parts,fresh_words=len(nw),fresh_paths=len(np0)),indent=2)+'\n')
if __name__=='__main__':main()
