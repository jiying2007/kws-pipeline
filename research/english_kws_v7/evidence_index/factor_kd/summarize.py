import collections,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def summary(rs):
 g=collections.defaultdict(list)
 for r in rs:g[r['pair']].append(r)
 if any(len(v)!=2 or {r['role']for r in v}!={0,1}for v in g.values()):raise ValueError('pair count')
 return dict(n=len(rs),pairs=len(g),complete=sum(all(r['unique']for r in v)for v in g.values()),**{k:sum(r[k]for r in rs)for k in ('unique','foil','foreign','exact','relative','onset','tail')},support=sum(r['unique'] and r['ref_mass']>=.1 and r['conditional']>=.9 for r in rs),ref_median=float(np.median([r['ref_mass']for r in rs])))
def main():
 r=J(P/'receipt.json');out={};prior=J(C/'receipt.json')['results'];n=0
 for a,m in r['results'].items():
  assert sha(P/(a+'-model.pt'))==m['model_sha']
  if a in ('frozen12','prior_full'):
   old=prior['w2v_hidden12-'+('frozen'if a=='frozen12'else'full')]
   for s,rs in m['rows'].items():
    if s=='held':continue
    lookup={x['key']:x for x in old['rows']['held'if s=='prior_held'else s]}
    for x in rs:
     if x['condition']=='white':continue
     y=lookup[x['key']]
     if any(x[k]!=y[k]for k in ('unique','foil','relative','exact')):raise ValueError('frozen parity')
  aout={}
  for s,rs in m['rows'].items():
   g=collections.defaultdict(list)
   for row in rs:
    g[s+'|'+row['condition']].append(row)
    if s=='held':g[s+'|'+row['condition']+'|'+str(row['family'])].append(row);g[s+'|'+row['condition']+'|'+row['root']].append(row)
   aout.update({k:summary(v)for k,v in g.items()})
  n+=sum(map(len,m['rows'].values()))
  out[a]=dict(**{k:v for k,v in m.items()if k!='rows'},metrics=aout)
 agg=dict(scope='Pure synthetic ordinary words, offline W2V readouts. Equal schedule and labels; no target voice, threshold fit, live callback, continuous FAR or device gate. Prior boards exposed. Fresh held paths absent in inspected prior designs; roots shared and some voices exposed.',readouts=n,updates=sum(m['updates']for m in r['results'].values()),gate=r['gate'],arms=out,frontend={k:v for k,v in J(P/'frontend-receipt.json').items()if k!='mismatch'},teacher=J(P/'tdt-aggregate.json'),homophone=J(P/'tdt-homophone-aggregate.json'),noise=J(P/'noise-aggregate.json'))
 (P/'aggregate.json').write_text(json.dumps(agg,indent=2)+'\n')
 for a,v in out.items():
  m=v['metrics'];print(a,'held',[(m['held|'+c]['unique'],m['held|'+c]['complete'],m['held|'+c]['support'])for c in ('clean','white','am_high')],'old transfer noise',m['transfer|5dB']['unique'],'base noise',m['base|5dB']['unique'],'prior held',m['prior_held|clean']['unique'],m['prior_held|5dB']['unique'],'foreign',sum(x['foreign'] for k,x in m.items()if k.count('|')==1))
 print('readouts',n,'updates',agg['updates'],'gate',agg['gate'],'teacher',agg['teacher'])
if __name__=='__main__':main()
