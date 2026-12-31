"""Public aggregate only, no row-level labels, raw PCM, or weights."""
from pathlib import Path
import json,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.load(open(p))
def stat(rs):
 g=collections.defaultdict(list)
 for r in rs:g[r['pair'],r['condition']].append(r)
 if not all(len(z)==2 and {r['role']for r in z}=={0,1}for z in g.values()):raise ValueError('incomplete paired denominator')
 return dict(n=len(rs),unique=sum(r['unique']for r in rs),any_body=sum(bool(r['body'])for r in rs),foil=sum(bool(r['foil'])for r in rs),exact=sum(r['exact']for r in rs),edits=sum(r['edits']for r in rs),reference=sum(r['ref']for r in rs),relative=sum(r['relative']for r in rs),pair_unique=sum(all(r['unique']for r in z)for z in g.values()),pair_relative=sum(all(r['relative']for r in z)for z in g.values()),pairs=len(g))
def main():
 inp=J(P/'readout-receipt.json');feat=J(P/'feature-receipt.json');out={}
 for arm,a in inp['results'].items():
  z={k:a[k]for k in ('params','model_sha','updates','loss_last')}
  for split,rr in a['rows'].items():
   by=collections.defaultdict(list)
   for r in rr:
    by[r['condition']].append(r);by[r['root']+'|'+r['condition']].append(r)
    if split=='transfer':by[r['condition']+'|'+str(int(r['voice_new']))+str(int(r['carrier_new']))].append(r)
   z[split]={k:stat(v)for k,v in by.items()}
  out[arm]=z
 prior=J(R/'v1321_sequence/blank-prior-receipt.json')['results']['blank_prior']
 old={s:{c:dict(n=sum(r['condition']==c for r in prior[s]),unique=sum(r['unique_body']and r['condition']==c for r in prior[s]))for c in ('clean','5dB')}for s in ('train','check')}
 result=dict(scope='All data exposed, offline upper-bound pilot not real-time or acceptance. W2V hidden0 contains positional contextual convolution and utterance normalization. Whole-model resource cost not head parameter count.',actual_encoder_forwards=feat['actual']+1,actual_distinct_conditions=feat['actual'],weights=feat['asset_sha'],encoder_revision=feat['revision'],prior_model_sha=prior['model_sha'],prior=old,arms=out)
 (P/'readout-aggregate.json').write_text(json.dumps(result,indent=2)+'\n')
 for arm,z in out.items():print(arm,[(sp,c,z[sp][c]['unique'],z[sp][c]['pair_unique'],z[sp][c]['edits'],z[sp][c]['reference'])for sp in ('train','check','transfer')for c in ('clean','5dB')],flush=True)
if __name__=='__main__':main()
