"""Report stronger TDT observer without treating masked labels as hits."""
import json,hashlib,collections,itertools
from pathlib import Path
import numpy as np
from metrics import words
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));D=J(P/'board.json');lookup={r['key']:r for r in D['rows']};T=J(P/'tdt-receipt.json');R=J(P/'result.json');extra=P/'tdt-noise-mask-receipt.json'
if extra.exists():
 q=J(extra);assert q['model_sha']==T['model_sha'];T['rows']+=q['rows'];T['actual_examples']+=q['actual_examples'];T['scope']+='; all registered noisy mask/sham rows in post-exposure extension'
rows=[]
for q in T['rows']:
 r=lookup[q['key']];assert q['pcm_sha']==r['pcm_sha'];rows.append(dict(r,**{k:v for k,v in q.items()if k not in r}))
out={}
for root,cond,arm in itertools.product(('all','kitten','piper'),('clean','5dB'),('original','body_absent','carrier_sham')):
 a=[r for r in rows if r['condition']==cond and r['arm']==arm and(root=='all'or r['root']==root)]
 if not a:continue
 g=collections.defaultdict(dict)
 for r in a:g[r['pair']][r['role']]=r
 assert all(set(x)=={0,1}for x in g.values())
 out['|'.join((root,cond,arm))]=dict(n=len(a),pairs=len(g),unique=sum(r['unique_body']for r in a),strict=sum(r['body_correct']for r in a),foil=sum(r['unique_foil']for r in a),any_assoc=sum(bool(set(words(r['decoded']))&{r['body'],r['foil_body']})for r in a),complete=sum(all(r['unique_body']for r in p.values())for p in g.values()),timestamps_n=sum(bool(r.get('timestamps'))for r in a),token_times_length_match=sum(len(r.get('tokens',[]))==len(r.get('timestamps',[]))and bool(r.get('tokens'))for r in a))
# Same mask geometry compare all three lexical observers; separate from frozen dual gate.
q={r['key']:r for r in rows};W={r['key']:r for r in J(P/'w2v-receipt.json')['rows']};H={r['key']:r for r in J(P/'whisper-receipt.json')['rows']};G={}
for root in ('all','kitten','piper'):
 for cond in ('clean','5dB'):
  rr=[r for r in rows if r['condition']==cond and r['arm']=='original'and(root=='all'or r['root']==root)];a=collections.defaultdict(list)
  for r in rr:
   k=r['key'];a[r['pair']].append(r['unique_body']and W[k]['unique_body']and W[k]['located']and H[k]['unique_body'])
  G['|'.join((root,cond))]=dict(n=len(rr),triple_loc=sum(sum(v)for v in a.values()),complete=sum(all(v)for v in a.values()),pairs=len(a))
R['tdt']=dict(actual=T['actual_examples'],scope=T['scope'],model_sha=T['model_sha'],metrics=out,triple=G)
R['actual_observer_examples']=sum(x['actual']for x in R['models'].values())+T['actual_examples'];(P/'result.json').write_text(json.dumps(R,indent=2)+'\n')
for k,v in out.items():print(k,v)
print('triple',G)
