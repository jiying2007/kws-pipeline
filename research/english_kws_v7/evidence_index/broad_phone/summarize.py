import collections,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def summary(rr):
 g=collections.defaultdict(list)
 for r in rr:g[r['pair']].append(r)
 assert all(len(v)==2 and {x['role']for x in v}=={0,1}for v in g.values())
 ref=collections.Counter();correct=collections.Counter()
 for r in rr:ref.update(r['new_ref_by_phone']);correct.update(r['new_correct_by_phone'])
 return dict(new_phone_detail={q:dict(ref=n,correct=correct[q])for q,n in sorted(ref.items())},n=len(rr),pairs=len(g),complete=sum(all(x['unique']for x in v)for v in g.values()),**{k:sum(r[k]for r in rr)for k in ('unique','foil','foreign','exact','edits','ref_len','new_ref','new_correct','new_emit','representable')})
def main():
 d=J(P/'receipt.json')['results'];ref=d['prior26'];masked=d['masked40'];assert set(ref['rows'])==set(masked['rows'])
 for s in ref['rows']:
  for a,b in zip(ref['rows'][s],masked['rows'][s]):
   if a!=b:raise ValueError('masked 40 replay mismatch '+s+':'+a['key'])
 prev=J(R/'v1325_factor_kd/receipt.json')['results']['prior_full']['rows']
 for s,v in ref['rows'].items():
  if s not in ('base','transfer','old_held','prior_held'):continue
  k={'old_held':'prior_held','prior_held':'held'}.get(s,s);lookup={r['key']:r for r in prev[k]}
  for r in v:
   if r['post_sha']!=lookup[r['key']]['post_sha']:raise ValueError('prior checkpoint cached replay mismatch '+s+':'+r['key'])
 out={};n=0
 for a,m in d.items():
  assert sha(P/(a+'-model.pt'))==m['model_sha'];g=collections.defaultdict(list)
  for s,rr in m['rows'].items():
   n+=len(rr)
   for r in rr:
    g[s+'|'+r['condition']].append(r)
    if s.startswith('held_'):
     g[s+'|'+r['condition']+'|'+r['root']].append(r);g[s+'|'+r['condition']+'|family'+str(r['family'])].append(r)
  out[a]=dict(**{k:v for k,v in m.items()if k!='rows'},metrics={k:summary(v)for k,v in g.items()})
 f=J(P/'frontend-receipt.json');f.pop('piper_mismatch');D=J(P/'design.json')
 agg=dict(scope='Pure synthetic task-specific ordinary phone readouts; offline W2V, no threshold fit, complete word and false nominal absent query counts not live events. Expanded map preserves old IDs; no old alphabet renormalization for comparisons; legacy can never emit new phones.',updates=sum(m['updates']for m in d.values()),readouts=n,masked_parity_rows=sum(map(len,ref['rows'].values())),old_vocab=D['old_vocab'],new_vocab=D['new_vocab'],vocab_sha=hashlib.sha256(json.dumps(D['new_vocab'],separators=(',',':')).encode()).hexdigest(),coverage=D['coverage'],split_coverage=D['split_coverage'],frontend=f,tdt=J(P/'tdt-aggregate.json'),noise=J(P/'noise-aggregate.json'),coverage_by_arm=J(P/'coverage-aggregate.json'),arms=out)
 (P/'aggregate.json').write_text(json.dumps(agg,indent=2)+'\n')
 for a,v in out.items():
  m=v['metrics'];print(a,'new held broad',[(m['held_broad|'+c]['unique'],m['held_broad|'+c]['complete'],m['held_broad|'+c]['new_correct'],m['held_broad|'+c]['new_ref'])for c in ('clean','white','am_high')],'shared',[(m['held_shared|'+c]['unique'],m['held_shared|'+c]['complete'])for c in ('clean','white','am_high')],'extensions',[(m['held_broad_extension|'+c]['unique'],m['held_shared_extension|'+c]['unique'])for c in ('clean','white','am_high')],'old transfer',m['transfer|5dB']['unique'],'base',m['base|5dB']['unique'],'foreign',sum(x['foreign']for k,x in m.items()if k.count('|')==1),flush=True)
 print('updates',agg['updates'],'readouts',n,'parity',agg['masked_parity_rows'],'tdt',agg['tdt'],flush=True)
if __name__=='__main__':main()
