"""Full crossing, reciprocal PCM and exact event accounting contracts."""
from pathlib import Path
import json,hashlib,collections,numpy as np,sys
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.loads(p.read_text());H=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 d=J(P/'check-manifest.json');s=J(P/'check-selection.json');Z=np.load(P/'check-audio.npz');rows=d['rows'];assert len(rows)==192 and sha(P/'check-audio.npz')==d['audio_sha'] and sha(P/'check-selection.json')==d['selection_sha']
 g=collections.defaultdict(dict);h=collections.defaultdict(set)
 for r in rows:
  k=tuple(r[x]for x in ('root','voice','carrier','family','condition','role'));assert k not in g
  y=Z[r['pcm_key']];assert H(y)==r['pcm_sha']
  assert r['source']==(str(661+r['voice'])if r['root']=='piper'else ('otis','eleanor')[r['voice']])
  g[k]=r;h[k[:-1]].add(r['role'])
 assert len(g)==2*2*2*6*2*2 and all(v=={0,1}for v in h.values())
 n=0
 for k,r in g.items():
  if k[4]=='white5' and k[5]==0:
   a=g[k[:-1]+(1,)];assert r['noise_sha']==a['noise_sha'];n+=1
 assert n==48
 print('full factorial',len(g),'shared reciprocal noise',n,'unique families',len(s['families']))
if __name__=='__main__':main()
