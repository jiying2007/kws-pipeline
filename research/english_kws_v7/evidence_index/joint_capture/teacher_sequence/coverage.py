"""Nominal context coverage, using each lexical role × carrier once."""
from pathlib import Path
import json,collections
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p))
train=J(R/'v1320_grounded/design.json');check=J(R/'v1321_sequence/design.json');norm=lambda x:tuple(p.rstrip('012')for p in x)
def templates(d):
 g={}
 for r in d['rows']:g[r['family'],r['role'],r['carrier']]=r
 return list(g.values())
def ng(q,n):return [q[i:i+n]for i in range(len(q)-n+1)]
T=templates(train);C=templates(check);out={}
for n in (1,2,3):
 s=set(sum([ng(norm(r['phones']),n)for r in T],[]));a=sum([ng(norm(r['phones']),n)for r in C],[]);out[str(n)]=dict(total=len(a),seen=sum(x in s for x in a),unique_train=len(s))
bodies={};train_b={n:set(sum([ng(norm(r['phones']),n)for r in T],[]))for n in (2,3)}
for f in check['families']:
 for role,p in enumerate(f['phones']):
  q=norm(p);bodies[f"{f['family']}|{role}"]=dict(body=q,bigrams=[dict(phones=a,seen=a in train_b[2])for a in ng(q,2)],trigrams=[dict(phones=a,seen=a in train_b[3])for a in ng(q,3)])
(P/'coverage.json').write_text(json.dumps(dict(phrase_context=out,bodies=bodies,scope='Nominal stress-stripped labels; known G2P actual differences not verified as true phone context. Unique lexical × carrier templates, not multiplied by voice/noise.'),indent=2)+'\n')
print(out, 'body all bigrams',sum(all(x['seen']for x in b['bigrams'])for b in bodies.values()),'trigrams',sum(sum(x['seen']for x in b['trigrams'])for b in bodies.values()))
