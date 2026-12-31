import collections,json,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def group_metrics(rr):
 g=collections.defaultdict(list)
 for r in rr:g[r['pair']].append(r)
 assert all(len(v)==2 and {x['role']for x in v}=={0,1}for v in g.values())
 t={k:dict(ref=sum(r['target_ref'][k]for r in rr),correct=sum(r['target_correct'][k]for r in rr),absent_trigger=sum(bool(r['target_emit'][k])for r in rr if not r['target_ref'][k]))for k in ('HH','TH')}
 return dict(n=len(rr),pairs=len(g),complete=sum(all(x['unique']for x in v)for v in g.values()),target=t,role_unique=[sum(r['unique']and r['role']==i for r in rr)for i in (0,1)],**{k:sum(r[k]for r in rr)for k in ('unique','foil','foreign','exact','edits','ref_len')})
def main():
 d=J(P/'receipt.json');out={};n=0;ts=J(P/'tdt-feature-receipt.json');manifest=J(P/'manifest.json');meta={r['id']:r for r in ts['rows']}
 # Exact historical logits on the common transfer set: V1327/V1328 frozen state and archived features.
 for name,folder,arm in [('prior_v1327',R/'v1327_context_diversity','diverse_fusion'),('prior_v1328',R/'v1328_band_snr','mixed')]:
  old={r['key']:r for r in J(folder/'receipt.json')['results'][arm]['rows']['transfer']}
  for r in d['rows'][name]:
   if r['dataset']=='transfer':assert r['post_sha']==old[r['key']]['post_sha'],(name,r['key'])
 seen=[]
 for name,m in d['arms'].items():
  if m['status']=='TRAINED':
   assert sha(P/(name+'-model.pt'))==m['model_sha'];seen.append(m['train_instances']);assert sum(m['train_instances'].values())==7680
 assert all(x==seen[0]for x in seen)
 for a,rr in d['rows'].items():
  n+=len(rr);g=collections.defaultdict(list)
  for r in rr:
   s=r['dataset'];g[s+'|'+r['condition']].append(r)
   if s.startswith('held_'):
    g[s+'|'+r['condition']+'|'+r['root']].append(r);g[s+'|'+r['condition']+'|family'+str(r['family'])].append(r)
  out[a]=dict(**d['arms'][a],metrics={k:group_metrics(v)for k,v in g.items()})
 for a,m in d['arms'].items():
  if a not in out:out[a]=m
 spans=collections.defaultdict(list)
 for r in manifest['rows']:
  z=meta[r['id']];spans[r['dataset']].append((z['fbank_frames'],z['encoded_frames'],z['min_ctc_frames'],r['physical_release']))
 frame={k:dict(n=len(v),native_min=min(x[1]for x in v),native_median=float(np.median([x[1]for x in v])),native_max=max(x[1]for x in v),min_path_median=float(np.median([x[2]for x in v])),native_impossible=sum(x[1]<x[2]for x in v),median_ms=float(np.median([x[3]/16 for x in v])))for k,v in spans.items()}
 par=J(P/'parity-receipt.json');front=J(P/'frontend-receipt.json');front.pop('piper_mismatch')
 noise=collections.defaultdict(list)
 for r in J(P/'board.json')['pairs']:noise[r['split']+'|'+r['condition']].append(r)
 nz={k:dict(pairs=len(v),broad_median=float(np.median([r['broad_db']for r in v])),high_body_median=float(np.median([r['high_body_db']for r in v])))for k,v in noise.items()}
 agg=dict(scope='Same synthetic labels and update schedule; native TDT 80ms and learned virtual slots, no actual release timing; direct free TDT decoder shares representation, no product V3 FAR/SSC305.',updates=sum(m.get('updates',0)for m in d['arms'].values()),readouts=n,topology=d['topology'],frames=frame,parity={k:v for k,v in par.items()if k!='rows'},frontend=front,noise=nz,tdt_decode=J(P/'tdt-decode-aggregate.json'),arms=out)
 (P/'aggregate.json').write_text(json.dumps(agg,indent=2)+'\n')
 for a,m in out.items():
  if 'metrics'not in m:print(a,m);continue
  g=m['metrics'];print(a,[(c,sum(g[s+'|'+c]['unique']for s in ('held_HH','held_TH')),sum(g[s+'|'+c]['complete']for s in ('held_HH','held_TH')),sum(g[s+'|'+c]['target'][s.split('_')[1]]['correct']for s in ('held_HH','held_TH')),sum(g[s+'|'+c]['foreign']for s in ('held_HH','held_TH')))for c in ('clean','white5','protected0')],'transfer',g['transfer|clean']['unique'],g['transfer|5dB']['unique'],'base',g['base|5dB']['unique'],flush=True)
 print('updates',agg['updates'],'readouts',n,'frames',frame,'topology',d['topology'],flush=True)
if __name__=='__main__':main()
