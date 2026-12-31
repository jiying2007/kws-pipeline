"""Paired family-level aggregate, no per-utterance labels or raw recordings."""
import json,collections
from pathlib import Path
P=Path(__file__).resolve().parent
J=lambda p:json.load(open(p))
def stat(rr):
 g=collections.defaultdict(list)
 for r in rr:g[r['pair'],r['condition']].append(r)
 if not all(len(z)==2 and {r['role']for r in z}=={0,1}for z in g.values()):raise ValueError('incomplete paired denominator')
 return dict(n=len(rr),unique=sum(r['unique']for r in rr),foil=sum(bool(r['foil'])for r in rr),foreign_events=sum(r['foreign']for r in rr),foreign_clips=sum(bool(r['foreign'])for r in rr),exact=sum(r['exact']for r in rr),edits=sum(r['edits']for r in rr),reference=sum(r['ref']for r in rr),relative=sum(r['relative']for r in rr),onset=sum(r['onset_present']for r in rr),tail=sum(r['tail_present']for r in rr),pair_unique=sum(all(r['unique']for r in z)for z in g.values()),pair_relative=sum(all(r['relative']for r in z)for z in g.values()),pairs=len(g))
def main():
 inp=J(P/'receipt.json');out={}
 for label,a in inp['results'].items():
  z={k:a[k]for k in ('params','initial_sha','model_sha','updates','loss_last','fit_seconds','old_train_forward_kl')}
  if 'mix_parent_sha' in a:z['mix_parent_sha']=a['mix_parent_sha']
  for split,rr in a['rows'].items():
   by=collections.defaultdict(list)
   for r in rr:
    by[r['condition']].append(r);by[r['root']+'|'+r['condition']].append(r)
    if split=='transfer':by[r['condition']+'|'+str(int(r['voice_new']))+'|'+str(int(r['carrier_new']))].append(r)
    if split=='held':
     by[r['condition']+'|family'+str(r['family'])].append(r)
   z[split]={k:stat(v)for k,v in by.items()}
  out[label]=z
 cov=J(P/'design.json')['coverage']
 coverage={arm:{k:sum(r['coverage'][arm][k]for r in cov)for k in ('left','internal','n','right')} for arm in ('full','control')}
 f=J(P/'feature-receipt.json')
 result=dict(scope='New ordinary words relative to inspected boards only, same frozen test PCM, two held families. Offline whole-utterance readout/not causal events, no product acceptance. Foreign events are raw collapsed phone sequence occurrences on clips whose nominal label does not contain the query, not independent-stream FAR.',actual_encoder_forwards=f['actual']+1,coverage=coverage,arms=out,actual_updates=sum(a['updates']for a in out.values()),actual_head_inferences=sum(sum(len(rr)for rr in a['rows'].values())for a in inp['results'].values()))
 (P/'aggregate.json').write_text(json.dumps(result,indent=2)+'\n')
 for arm,z in out.items():print(arm,[(c,z['held'][c]['unique'],z['held'][c]['pair_unique'],z['held'][c]['foreign_events'],z['held'][c+'|family6']['unique'],z['held'][c+'|family7']['unique'],z['held'][c]['tail'])for c in ('clean','5dB')],flush=True)
 print('coverage',coverage,flush=True)
if __name__=='__main__':main()
