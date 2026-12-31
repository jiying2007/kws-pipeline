"""Replay actual V1325 TRAIN caches to test 26->40 vocabulary migration semantics."""
import collections,json,hashlib,sys
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context';V=R/'v1322_readout';F=R/'v1325_factor_kd'
sys.path.insert(0,str(R/'v1324_sequence_bins'));from sequence_mass_bins import partition
from vocab_migration import expand,encode,inject_mass,conditional_old
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 ck=F/'prior_full-model.pt';rec=J(F/'receipt.json')['results']['prior_full'];assert sha(ck)==rec['model_sha']
 c=torch.load(ck,weights_only=False);old=c['vocab'];new=expand(old);n=len(old)
 m=torch.nn.Linear(len(c['mu']),n);m.load_state_dict(c['state']);m.eval().requires_grad_(False)
 e=torch.nn.Linear(len(c['mu']),len(new));e.eval().requires_grad_(False)
 with torch.no_grad():
  e.weight.zero_();e.bias.fill_(-8.);e.weight[:n].copy_(m.weight);e.bias[:n].copy_(m.bias)
 assert torch.equal(e.weight[:n],m.weight)and torch.equal(e.bias[:n],m.bias)
 cache={};maps={}
 for ident,folder in [('old',V),('context',C),('fresh',F)]:
  f=J(folder/'feature-receipt.json');assert sha(folder/'features.npz')==f['archive_sha'];cache[ident]=np.load(folder/'features.npz');maps[ident]={(r['split'],r['key']):r for r in f['rows']}
 rows=[]
 def add(folder,rr,s,source,cache_split):
  fam={r['family']:r for r in J(folder/'design.json')['families']}
  for r in rr:
   i=r['body_index'];parts=r['parts'];ref=encode(r['phones'],new);foil=encode(sum(parts[:i]+[fam[r['family']]['phones'][1-r['role']]]+parts[i+1:],[]),new)
   a=cache[source][cache_split+':'+r['key']+'|w2v_hidden12'];z=maps[source][cache_split,r['key']]
   if H(a)!=z['feature_sha']['w2v_hidden12']or z['pcm_sha']!=r['pcm_sha']:raise ValueError('feature drift')
   rows.append((s,r,ref,foil,torch.from_numpy((a-c['mu'])/c['sd'])))
 for folder,s,source,cache_split,sp in [(R/'v1320_grounded','base','old','train',None),(C,'onset','context','new','onset'),(C,'full','context','new','full')]:
  add(folder,[r for r in J(folder/'board.json')['rows']if r['arm']=='original'and (sp is None or r['split']==sp)],s,source,cache_split)
 for s in ('base','onset','full'):
  add(R/'v1320_grounded'if s=='base'else C,[r for r in J(F/'board.json')['rows']if r['split']==s],s,'fresh','new')
 assert len(rows)==480
 Z=np.load(F/'prior_full-post.npz');lookup={(s,r['key']):r for s in ('base','onset','full')for r in rec['rows'][s]};g=collections.defaultdict(list);maxlog=0;maxpost=0;maxmass=0;maxratio=0
 with torch.inference_mode():
  for s,r,ref,foil,x in rows:
   z=m(x);p=z.log_softmax(-1).numpy();oldp=Z[s+':'+r['key']];assert H(oldp)==lookup[s,r['key']]['post_sha']
   maxpost=max(maxpost,float(np.max(abs(p-oldp))));q=e(x);maxlog=max(maxlog,float((q[:,:n]-z).abs().max()))
   a=partition(oldp,ref,foil);b=partition(inject_mass(oldp,len(new)-n,.01),ref,foil);d=partition(q.numpy(),ref,foil);cond,om=conditional_old(q.numpy(),n);cp=partition(cond,ref,foil)
   err=abs((b['log_ref']-a['log_ref'])-len(p)*np.log(.99));maxmass=max(maxmass,err);maxratio=max(maxratio,abs(b['conditional']-a['conditional']))
   if abs((d['log_ref']-cp['log_ref'])-om.sum())>1e-8 or abs(d['conditional']-cp['conditional'])>1e-9:raise ValueError('analytic partition drift')
   g[s+'|'+r['condition']].append(dict(frames=len(p),old=a['ref'],injected=b['ref'],raw_expansion=d['ref'],conditional=cp['ref'],ratio=a['conditional'],mass_multiplier_1pct=float(.99**len(p)),mass_multiplier_bias8=float(np.exp(om.sum()))))
 if maxpost>2e-5 or maxlog>2e-5 or maxmass>1e-8 or maxratio>1e-9:raise ValueError('masked/analytic parity')
 agg={}
 for k,v in g.items():
  agg[k]=dict(n=len(v),median_frames=float(np.median([r['frames']for r in v])),**{f+'_ge_10':sum(r[f]>=.1 and r['ratio']>=.9 for r in v)for f in ('old','injected','raw_expansion','conditional')},median_multiplier_1pct=float(np.median([r['mass_multiplier_1pct']for r in v])),median_multiplier_bias8=float(np.median([r['mass_multiplier_bias8']for r in v])))
 out=dict(scope='Actual 480 exposed ordinary TRAIN rows, no fit or held choice. Expanded 40-output copy old rows, new weights zero bias -8 only a diagnostic fixture, not calibration. 1% mass injected independently at each frame. Old labels retained, no blank alias. Exact CTC probability not cross-vocabulary comparable without policy.',old_vocab=old,expanded_vocab=new,missing=list(new[n:]),rows=len(rows),old_and_expanded_forwards=960,ctc_partitions=1920,masked_logit_max_error=maxlog,cached_logp_max_error=maxpost,analytic_logmass_max_error=maxmass,conditional_ratio_max_error=maxratio,metrics=agg)
 (P/'aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
