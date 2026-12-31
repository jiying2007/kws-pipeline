import collections,json,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def summary(rr):
 g=collections.defaultdict(list)
 for r in rr:g[r['pair']].append(r)
 assert all(len(v)==2 and {x['role']for x in v}=={0,1}for v in g.values())
 tar={k:dict(ref=sum(r['target_ref'][k]for r in rr),correct=sum(r['target_correct'][k]for r in rr),emit=sum(r['target_emit'][k]for r in rr),absent_trigger=sum(bool(r['target_emit'][k])for r in rr if not r['target_ref'][k]))for k in ('HH','TH')}
 return dict(n=len(rr),pairs=len(g),complete=sum(all(x['unique']for x in v)for v in g.values()),target=tar,role_unique=[sum(r['unique']and r['role']==i for r in rr)for i in (0,1)],**{k:sum(r[k]for r in rr)for k in ('unique','foil','foreign','exact','edits','ref_len')})
def contrasts(rows):
 g=collections.defaultdict(dict)
 for r in rows:g[r['pair'],r['role']][r['condition']]=r
 assert all(set(v)=={'clean','white5','protected_m5','protected0','white_match0'}for v in g.values())
 out={}
 for a,b in [('white5','protected_m5'),('white5','protected0'),('protected_m5','protected0'),('protected0','white_match0'),('clean','white_match0')]:
  out[a+'->'+b]=dict(n=len(g),gained=sum(not v[a]['unique']and v[b]['unique']for v in g.values()),lost=sum(v[a]['unique']and not v[b]['unique']for v in g.values()),both=sum(v[a]['unique']and v[b]['unique']for v in g.values()))
 return out
def main():
 d=J(P/'receipt.json')['results'];out={};n=0;prev=J(R/'v1327_context_diversity/receipt.json')['results'];board={r['key']:r for r in J(P/'board.json')['rows']}
 for a in ('prior_repeat_fusion','prior_diverse_fusion'):
  old=prev[a.removeprefix('prior_')]['rows']
  for s,v in d[a]['rows'].items():
   if s in ('held_HH','held_TH'):continue
   if s=='prior_held':
    lookup={r['key']:r for ss in ('held_HH','held_TH')for r in old[ss]}
   else:lookup={r['key']:r for r in old[s]}
   for r in v:
    if s in ('HH','TH'):
     if r['condition']!='clean':continue
     key=board[r['key']]['train_original_clean']
    else:key=r['key']
    assert r['post_sha']==lookup[key]['post_sha'],(a,s,key)
 tar=[tuple(m['train_phone_counts'][k]for k in ('HH','TH'))for a,m in d.items()if m['updates']];assert len(set(tar))==1,tar
 for a,m in d.items():
  assert sha(P/(a+'-model.pt'))==m['model_sha'];g=collections.defaultdict(list)
  for s,rr in m['rows'].items():
   n+=len(rr)
   for r in rr:
    g[s+'|'+r['condition']].append(r)
    if s.startswith('held_'):g[s+'|'+r['condition']+'|'+r['root']].append(r);g[s+'|'+r['condition']+'|family'+str(r['family'])].append(r)
  out[a]=dict(**{k:v for k,v in m.items()if k!='rows'},metrics={k:summary(v)for k,v in g.items()},contrasts={s:contrasts(m['rows'][s])for s in ('held_HH','held_TH')})
 front=J(P/'frontend-receipt.json');front.pop('piper_mismatch')
 agg=dict(scope='Pure synthetic ordinary full-word readouts; paired spectral oracle stimulus not denoiser, no continuous FAR or product acceptance.',updates=sum(m['updates']for m in d.values()),readouts=n,matched_target_phone_counts=list(tar[0]),frontend=front,noise=J(P/'noise-aggregate.json'),tdt=J(P/'tdt-aggregate.json'),tdt_homophones=J(P/'tdt-homophone-aggregate.json'),arms=out)
 (P/'aggregate.json').write_text(json.dumps(agg,indent=2)+'\n')
 for a,v in out.items():
  m=v['metrics'];print(a,[(c,sum(m[s+'|'+c]['unique']for s in ('held_HH','held_TH')),sum(m[s+'|'+c]['complete']for s in ('held_HH','held_TH')),sum(m[s+'|'+c]['target'][s.split('_')[1]]['correct']for s in ('held_HH','held_TH')))for c in ('clean','white5','protected_m5','protected0','white_match0')],'old transfer',m['transfer|5dB']['unique'],'base',m['base|5dB']['unique'], 'old held',[(c,m['prior_held|'+c]['unique'])for c in ('clean','white','am_high')],flush=True)
 print('updates',agg['updates'],'readouts',n,'target counts',agg['matched_target_phone_counts'],flush=True)
if __name__=='__main__':main()
