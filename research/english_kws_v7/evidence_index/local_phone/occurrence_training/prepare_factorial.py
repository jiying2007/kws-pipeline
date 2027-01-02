from pathlib import Path
import json,sys,collections,hashlib,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1352_local_phone'))
from prepare import make_pair,sha,H,J
def main():
 root=sys.argv[1];d=J(P/(root+'-align.json'));f=P/(root+'-raw.npz');assert sha(f)==d['raw_sha']and sha(P/'selection.json')==d['selection_sha'];z=np.load(f);g=collections.defaultdict(dict)
 for r in d['rows']:g[r['pair']][r['role']]=r
 rows=[];out={};stats=collections.defaultdict(collections.Counter)
 for p,a in sorted(g.items()):
  assert set(a)=={0,1};raw=[z[a[i]['key']]for i in (0,1)];assert all(H(y)==a[i]['raw_sha']for i,y in enumerate(raw))
  arrays,ns,gain=make_pair(raw,np.random.SeedSequence([1376,p,('piper','kitten','flite').index(root)]))
  for (c,i),y in arrays.items():
   r=a[i];key=f'{p}|{c}|{i}';out[key]=y;stats[r['split']+'|'+c]['roles']+=1;stats[r['split']+'|'+c]['qualified']+=int(r['qualified']);stats[r['split']+'|'+c]['rails']+=int(np.any(abs(y.astype(int))>=32767))
   rows.append(dict(r,condition=c,pcm_key=key,pcm_sha=H(y),samples=len(y),gain=gain,noise_sha=ns if c=='white5'else None,mark_offset=3200,critical=r['position']))
 dest=P/root;dest.mkdir(exist_ok=True);f=dest/'check-audio.npz';np.savez_compressed(f,**out);(dest/'check-manifest.json').write_text(json.dumps(dict(scope='predeclared factorial, native route and durations proxy',root=root,audio_sha=sha(f),selection_sha=d['selection_sha'],stats=stats,rows=rows,assets=d['assets']),separators=(',',':'))+'\n');print(root,dict(stats),flush=True)
if __name__=='__main__':main()
