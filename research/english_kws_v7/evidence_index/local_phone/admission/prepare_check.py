from pathlib import Path
import sys,json,hashlib,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1352_local_phone'))
from prepare import make_pair,sha,H,J,norm
def main():
 global P;P=P/sys.argv[1]
 out={};rows=[];pair=0;stats=collections.defaultdict(collections.Counter)
 for root in ('piper','kitten'):
  d=J(P/(root+'-align.json'));f=P/(root+'-check-raw.npz')
  if sha(f)!=d['check_sha']:raise ValueError('raw')
  z=np.load(f);g=collections.defaultdict(dict)
  for r in d['rows']:g[r['pair']][r['role']]=r
  for old,a in sorted(g.items()):
   if set(a)!={0,1}:raise ValueError('pair')
   raw=[z[a[i]['key']]for i in (0,1)]
   if any(H(y)!=a[i]['raw_sha']for i,y in enumerate(raw)):raise ValueError('PCM')
   arrays,ns,gain=make_pair(raw,np.random.SeedSequence([1364,a[0]["family"]] if sys.argv[1]=="train" else [1364,1,a[0]["family"]]))
   for (c,i),y in arrays.items():
    r=a[i];key=f'{pair}|{c}|{i}';out[key]=y;k=stats[root+'|'+c];k['roles']+=1;k['qualified']+=int(r['qualified']);k['unknown_span']+=int(r['span']is None);k['rails']+=int(np.any(abs(y.astype(np.int32))>=32767))
    rows.append(dict(r,pair=pair,original_pair=old,condition=c,pcm_key=key,pcm_sha=H(y),samples=len(y),gain=gain,noise_sha=ns if c=='white5'else None,mark_offset=3200,critical=r['position']))
   pair+=1
 f=P/'check-audio.npz';np.savez_compressed(f,**out);print('new board',len(rows),dict(stats),flush=True)
 (P/'check-manifest.json').write_text(json.dumps(dict(scope='fresh words and training-out voices, predeclared intent/nonintent; never fitted',audio_sha=sha(f),selection_sha=sha(P/'check-selection.json'),stats=stats,rows=rows),separators=(',',':'))+'\n')
if __name__=='__main__':main()
