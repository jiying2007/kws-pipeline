"""Separate canonical full-path admitted readout from body-native admission."""
import json,collections,ast
from pathlib import Path
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text())
def main():
 a=J(P/'private-admission.json');good={(r['root'],r['pair'],r['role'])for r in a if r['admitted']};m={}
 for rt in ('piper','kitten','flite'):
  for r in J(P/rt/'check-manifest.json')['rows']:m[str((rt,r['pcm_key']))]=r
 g=collections.defaultdict(collections.Counter)
 for r in J(P/'private-eval.json'):
  x=m[r['key']]
  if (x['root'],x['pair'],x['role'])not in good:continue
  k='|'.join(r[z]for z in ('arm','root','split','condition','panel'));c=g[k];c['n']+=1;c['body_phones']+=r['body_n'];c['carrier_phones']+=r['carrier_n'];c['whole_edits']+=r['whole_edits'];c.update(r['parts']);c['oracle_body_edits']+=r.get('body_edits',0);c['oracle_body_n']+=int('body_edits'in r);c['greedy_word']+=r['greedy_word'];c['release_n']+=int('release'in r)
  for label,e in r.get('release',{}).items():
   for k,v in e.items():c[label+'_'+k]+=v
 (P/'full-readout-aggregate.json').write_text(json.dumps(g,indent=2)+'\n')
if __name__=='__main__':main()
