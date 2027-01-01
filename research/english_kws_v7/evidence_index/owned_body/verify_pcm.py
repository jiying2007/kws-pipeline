"""Raw sample-level construction audit. Never treats generator time marks as truth."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def main():
 d=J(P/'manifest.json');f=P/'audio.npz'
 if sha(f)!=d['audio_sha']:raise ValueError('archive')
 z=np.load(f);groups=collections.defaultdict(dict);stats=collections.defaultdict(collections.Counter);body_lengths=collections.defaultdict(list);sample_sets=collections.defaultdict(set)
 for r in d['rows']:
  y=z[r['key']]
  if H(y)!=r['pcm_sha']or len(y)!=r['samples']:raise ValueError('PCM')
  groups[r['pair']][r['mode'],r['role']]=(r,y);s=stats[r['split']+'|'+r['root']];s['rows']+=1;s['rails']+=int(np.any(abs(y.astype(np.int32))>=32767))
  if r['mode']!='seam':sample_sets[r['split']].add(H(y))
  if r['mode']=='splice':body_lengths[r['root']].append(r['span'][1]-r['span'][0])
 for k,g in groups.items():
  if len(g)!=6:raise ValueError('pair modes')
  a,b=g['splice',0],g['splice',1];j,l=a[0]['slot']
  if a[0]['slot']!=b[0]['slot'] or not np.array_equal(a[1][:j],b[1][:j])or not np.array_equal(a[1][l:],b[1][l:]):raise ValueError('physical geometry')
  for role in (0,1):
   r,y=g['splice',role];s,e=r['span']
   if not j<=s<e<=l or np.any(y[j:s])or np.any(y[e:l]):raise ValueError('insertion')
   erased=y.copy();erased[j:l]=0
   if not np.array_equal(erased,g['seam',role][1]):raise ValueError('seam intervention')
  if not np.array_equal(g['seam',0][1],g['seam',1][1]):raise ValueError('seam role leakage')
  stats[a[0]['split']+'|'+a[0]['root']]['role_identical_seams']+=1
 for l in sample_sets:
  for r in sample_sets:
   if l!=r and sample_sets[l]&sample_sets[r]:raise ValueError('split PCM overlap')
 out=dict(scope='physical slot and exact raw isolated insertion known; role-matched erased support only; does not rule out seam artifacts between splice and natural sentences',manifest_sha=sha(P/'manifest.json'),audio_sha=sha(f),pairs=len(groups),stats=stats,body_total_ms={k:[min(v)/16,float(np.median(v))/16,max(v)/16]for k,v in body_lengths.items()},unique_pcm_by_split={k:len(v)for k,v in sample_sets.items()})
 (P/'construction-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out,flush=True)
if __name__=='__main__':main()
