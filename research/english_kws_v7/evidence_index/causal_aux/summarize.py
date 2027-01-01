import json,collections
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p))
def calc(v):
 out={}
 for mode in ('early','late'):
  g=collections.defaultdict(list);own=pres=0;prespos=presneg=0;ownrole=[0,0];delay=[]
  for r in v:
   a,b=r[mode];o=(a>=0)==bool(r['ownership']);p=(b>=0)==bool(r['presence']);own+=o;pres+=p;ownrole[r['role']]+=o;prespos+=p and r['presence'];presneg+=p and not r['presence'];g[r['group'],r['onset'],r['condition']].append(o);delay.append((r['release'][0 if mode=='early'else 1]*160-r['body_interval'][1])/16)
  states=collections.defaultdict(list)
  for r in v:
   z=('coda' if r['role'] else 'base')+'|'+('same_onset'if r['onset'] else 'vowel');states[z].append(r)
  state_metrics={k:dict(n=len(rr),own_correct=sum((r[mode][0]>=0)==bool(r['ownership'])for r in rr),presence_correct=sum((r[mode][1]>=0)==bool(r['presence'])for r in rr))for k,rr in states.items()}
  out[mode]=dict(states=state_metrics,n=len(v),own_correct=own,own_base_correct=ownrole[0],own_extension_correct=ownrole[1],presence_correct=pres,presence_positive_correct=prespos,presence_negative_correct=presneg,pair_complete=sum(len(x)==2 and all(x)for x in g.values()),pairs=len(g),release_delay_median_ms=float(np.median(delay)),release_delay_p95_ms=float(np.percentile(delay,95)))
 c=collections.Counter(r['event']for r in v);out['dense']=dict(n=len(v),hit=c['hit'],false=c['false'],wrong_time=c['wrong_time'],miss=c['miss'],reject=c['reject'])
 return out
def main():
 F=J(P/'combined-fit-receipt.json');D=J(P/'eval-receipt.json');out={}
 for a,m in D['arms'].items():
  G=collections.defaultdict(list)
  for r in m['rows']:
   s=r['split']
   for k in ('all',r['condition'],r['condition']+'|onset'+str(r['onset']),r['condition']+'|onset'+str(r['onset'])+'|'+('repeat_consonant'if r['family']<4 else'syllabic_overlap'),r['root'],'family'+str(r['family'])):G[s,k].append(r)
  res={'|'.join(k):calc(v)for k,v in G.items()};out[a]=dict(fit=F['arms'][a],actual=m['actual'],host_elapsed=m['host_elapsed'],metrics=res)
  for k,v in res.items():
   if k.startswith('CHECK|')and ('onset' in k or k.endswith('|all')):print(a,k,v,flush=True)
 (P/'aggregate.json').write_text(json.dumps(dict(scope='Research-only nominal release proxy plus unconditioned auxiliary dense callbacks; no product KWS or true FAR. Ownership-only presence head is untrained and must not be treated as evidence.',arms=out),indent=2)+'\n')
if __name__=='__main__':main()
