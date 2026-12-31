"""Same-alphabet exact transcript partition by model; mass not cross-slot calibrated."""
import json,hashlib,collections,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1324_sequence_bins'));from sequence_mass_bins import partition
sys.path.insert(0,str(R/'v1325_vocab_migration'));from vocab_migration import encode
J=lambda p:json.load(open(p));H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 d=J(P/'design.json');fam={r['family']:r for r in d['families']};vocab=d['new_vocab'];b=[r for r in J(P/'manifest.json')['rows']if r['dataset'].startswith('held')];assert len(b)==144
 res={};receipt=J(P/'receipt.json')
 for a,rr in receipt['rows'].items():
  z=np.load(P/(a+'-post.npz'));lookup={r['id']:r for r in rr};g=collections.defaultdict(list)
  for r in b:
   p=z[r['id']];h=lookup[r['id']];assert H(p)==h['post_sha']and p.shape[1]==40;parts=r['parts'];i=r['body_index'];ref=r['y'];foil=encode(sum(parts[:i]+[fam[r['family']]['phones'][1-r['role']]]+parts[i+1:],[]),vocab);v=partition(p,ref,foil)
   g[r['dataset']+'|'+r['condition']].append(dict(v,unique=h['unique']))
  res[a]={k:dict(n=len(v),median_ref=float(np.median([x['ref']for x in v])),relative=sum(x['log_ref']>x['log_foil']for x in v),unique_support=sum(x['unique'] and x['ref']>=.1 and x['conditional'] is not None and x['conditional']>=.9 for x in v),ref_gt_other=sum(x['ref']>x['other']for x in v))for k,v in g.items()}
 (P/'mass-aggregate.json').write_text(json.dumps(dict(scope='Same-discrete vocabulary exact whole-sentence CTC paths. Different slot counts change path denominator; no cross-grid calibrated confidence or event-level claim.',readouts=144*len(res),arms=res),indent=2)+'\n')
 print(res)
if __name__=='__main__':main()
