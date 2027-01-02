"""Per-original-callback duration dependency and full replay counterfactual, separate."""
from pathlib import Path
import collections,json,numpy as np
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text())
def main():
 result={}
 for arm in ('dense','sequence_long'):
  d=J(P/(arm+'-receipt.json'));C=collections.defaultdict(collections.Counter);E=collections.defaultdict(lambda:collections.defaultdict(collections.Counter));seen=set();delta=collections.defaultdict(list)
  for r in d['records']:
   k=(r['split'],str(r['cut']),'matched'if r['kind']=='matched'else 'false')
   c=C[k];c['events']+=1;c['chosen_min2']+=int(2 in r['chosen_durations']);c['chosen_argmin2']+=int(r['chosen_durations'][r['chosen_argmin']]==2)
   c['same_score']+=int(r['same_score']);c['changed_still_pass']+=int(not r['same_score'] and r['still_pass']);c['below_cut']+=int(not r['still_pass'])
   c['forced_slot_at_optimum']+=int(bool(r['optimal_feasible']['forced_short']));c['forced_slot_at_cut']+=int(bool(r['forced_at_cut']));c['joint_conflict']+=int(r['any_joint_conflict'])
   c['original_query_wins_after']+=int(r['same_winner'])
   c['argmin_not_forced']+=int(bool(r['forced_at_cut'])and r['chosen_argmin']not in r['forced_at_cut'])
   c['short_choice_but_same_score']+=int(2 in r['chosen_durations']and r['same_score'])
   delta[k].append(r['score']-r['all3']);seen.add((r['split'],r['stream'],r['query'],r['t']))
  for r in d['events']:
   k=(r['split'],str(r['cut']));E[k]['old'].update(r['old']);E[k]['min3'].update(r['min3'])
  M={'|'.join(k):dict(c,median_score_drop=float(np.median(delta[k])))for k,c in C.items()}
  for k,c in M.items():assert c['events']==c.get('same_score',0)+c.get('changed_still_pass',0)+c.get('below_cut',0) and c.get('below_cut',0)==c.get('forced_slot_at_cut',0)+c.get('joint_conflict',0)
  result[arm]=dict(sha=d['model_sha'],forward=d['forward'],streams=d['streams'],seconds=d['seconds'],score_cells=d['score_cells'],original_check_parity=d['check_parity'],callback_instances=len(d['records']),unique_endpoints=len(seen),same_endpoint=M,full_replay={'|'.join(k):v for k,v in E.items()})
  for k,v in M.items():
   if k.split('|')[1]=='0.0':print(arm,k,v)
  for k,v in E.items():
   if k[1] in ('0.0','0.5'):print(arm,k,{a:(x['matched'],x['false'],x['intents'])for a,x in v.items()})
 (P/'public-aggregate.json').write_text(json.dumps(dict(scope='actual exposed TRAIN/admitted crossed and V1362 development; no new fit, same endpoint is not replay result; fixed min>=3 only diagnostic',arms=result,decision='NO_PROMOTION'),indent=2)+'\n')
if __name__=='__main__':main()
