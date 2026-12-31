import collections,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def summary(rr):
 g=collections.defaultdict(list)
 for r in rr:g[r['pair']].append(r)
 assert all(len(v)==2 and {x['role']for x in v}=={0,1}for v in g.values())
 tar={k:dict(ref=sum(r['target_ref'][k]for r in rr),correct=sum(r['target_correct'][k]for r in rr),emit=sum(r['target_emit'][k]for r in rr),absent_emit=sum(r['target_emit'][k]for r in rr if not r['target_ref'][k]),absent_rows=sum(not r['target_ref'][k]for r in rr),absent_trigger=sum(bool(r['target_emit'][k])for r in rr if not r['target_ref'][k]))for k in ('HH','TH')}
 return dict(n=len(rr),pairs=len(g),complete=sum(all(x['unique']for x in v)for v in g.values()),target=tar,role_unique=[sum(r['unique']and r['role']==i for r in rr)for i in(0,1)],**{k:sum(r[k]for r in rr)for k in ('unique','foil','foreign','exact','edits','ref_len')})
def main():
 d=J(P/'receipt.json');out={};n=0;prev=J(R/'v1326_broad_phone/receipt.json')['results']['expanded_mixed']['rows']
 for s,v in d['results']['prior_mixed']['rows'].items():
  if s not in ('base','transfer','old_held','prior_broad'):continue
  lookup={r['key']:r for r in prev['broad'if s=='prior_broad'else s]}
  for r in v:
   if r['post_sha']!=lookup[r['key']]['post_sha']:raise ValueError('prior cached replay mismatch '+s+':'+r['key'])
 tar=[tuple(m['train_phone_counts'][k]for k in ('HH','TH'))for a,m in d['results'].items()if m['updates']]
 assert len(set(tar))==1,tar
 for a,m in d['results'].items():
  assert sha(P/(a+'-model.pt'))==m['model_sha'];g=collections.defaultdict(list)
  for s,rr in m['rows'].items():
   n+=len(rr)
   for r in rr:
    g[s+'|'+r['condition']].append(r)
    if s.startswith('held_'):g[s+'|'+r['condition']+'|'+r['root']].append(r);g[s+'|'+r['condition']+'|family'+str(r['family'])].append(r)
  out[a]=dict(**{k:v for k,v in m.items()if k!='rows'},metrics={k:summary(v)for k,v in g.items()})
 f=J(P/'frontend-receipt.json');f.pop('piper_mismatch')
 cov={k:{'train_phone_count':len(v['train']['all_phones']),'held_body_phones':v['held']['body_phones'],**v['transfer']}for k,v in J(P/'design.json')['coverage'].items()}
 agg=dict(scope='Pure synthetic ordinary full-word readouts; two-by-two data x feature, same HH/TH label counts, not causal W2V. No continuous FAR or product acceptance.',updates=sum(m['updates']for m in d['results'].values()),readouts=n,init_fusion_max_logit_error=d['init_fusion_max_logit_error'],low_norm_model_sha=d['low_norm_model_sha'],matched_target_phone_counts=list(tar[0]),coverage=cov,frontend=f,noise=J(P/'noise-aggregate.json'),tdt=J(P/'tdt-aggregate.json'),arms=out)
 (P/'aggregate.json').write_text(json.dumps(agg,indent=2)+'\n')
 for a,v in out.items():
  m=v['metrics']
  print(a,[(s,[ (m[s+'|'+c]['unique'],m[s+'|'+c]['complete'],m[s+'|'+c]['target'][s.split('_')[1]]['correct'],m[s+'|'+c]['target'][s.split('_')[1]]['absent_trigger'])for c in ('clean','white','am_high')])for s in ('held_HH','held_TH')],'old transfer',m['transfer|5dB']['unique'],'base',m['base|5dB']['unique'],'foreign',sum(x['foreign']for k,x in m.items()if k.count('|')==1),flush=True)
 print('updates',agg['updates'],'readouts',n,'target counts',agg['matched_target_phone_counts'],'fusion max',agg['init_fusion_max_logit_error'],flush=True)
if __name__=='__main__':main()
