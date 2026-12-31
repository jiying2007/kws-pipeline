"""Compare same-40-alphabet full transcript and foil mass on new held rows."""
import json,hashlib,collections,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1324_sequence_bins'));from sequence_mass_bins import partition
sys.path.insert(0,str(R/'v1325_vocab_migration'));from vocab_migration import encode
J=lambda p:json.load(open(p));H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 d=J(P/'design.json');fam={r['family']:r for r in d['families']};vocab=d['new_vocab'];b=[r for r in J(P/'board.json')['rows']if r['split'].startswith('held_')];assert len(b)==144
 res={}
 for a,m in J(P/'receipt.json')['results'].items():
  z=np.load(P/(a+'-post.npz'));lookup={(s,r['key']):r for s in ('held_HH','held_TH')for r in m['rows'][s]};g=collections.defaultdict(list)
  for r in b:
   s=r['split'];q=z[s+':'+r['key']];h=lookup[s,r['key']];assert H(q)==h['post_sha']and q.shape[1]==40
   i=r['body_index'];parts=r['parts'];ref=encode(r['phones'],vocab);foil=encode(sum(parts[:i]+[fam[r['family']]['phones'][1-r['role']]]+parts[i+1:],[]),vocab);v=partition(q,ref,foil)
   g[s+'|'+r['condition']].append(dict(v,unique=h['unique']))
  res[a]={k:dict(n=len(v),median_ref=float(np.median([x['ref']for x in v])),relative=sum(x['log_ref']>x['log_foil']for x in v),ref_ge_10=sum(x['ref']>=.1 and x['conditional']>=.9 for x in v),unique_support=sum(x['unique']and x['ref']>=.1 and x['conditional']>=.9 for x in v),ref_gt_other=sum(x['ref']>x['other']for x in v))for k,v in g.items()}
 (P/'mass-aggregate.json').write_text(json.dumps(dict(scope='Same 40-class held full-transcript mass exact partition, no threshold fitted or V3 event claim. Absolute mass diagnostic, not word-level detection probability.',readouts=144*len(res),arms=res),indent=2)+'\n')
 print(res)
if __name__=='__main__':main()
