"""Bind marks to actual PCM: reuse exact Piper original; retain new Kitten rerender
when waveform differs. Shared same-pair clean/5dB conditions. CHECK never fitted."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1350_query_coverage'
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def norm(q):return tuple(x.rstrip('012')for x in q)
def make_pair(xs,seed):
 L=max(map(len,xs))+6400;x=[np.pad(y.astype(float),(3200,L-3200-len(y)))for y in xs];n=np.random.default_rng(seed).normal(size=L);n*=np.sqrt(np.mean(np.stack(x)**2)/10**.5/np.mean(n*n));gain=min(1.,32100/max(np.max(abs(y+z))for y in x for z in (0,n)))
 return {(c,r):np.rint((x[r]+z)*gain).astype(np.int16)for c,z in [('clean',0),('white5',n)]for r in (0,1)},H(n),gain
def main():
 old=J(D/'manifest.json');oldfp=D/'audio.npz'
 if sha(oldfp)!=old['audio_sha']:raise ValueError('old archive')
 oldZ=np.load(oldfp);previous={(r['pair'],r['condition'],r['role']):r for r in old['rows']if r['admitted_train']}
 rows=[];new_train={};check={};counts=collections.defaultdict(collections.Counter);pairno=0;sets=collections.defaultdict(set);mismatch=[]
 for root in ('piper','kitten'):
  r=J(P/(root+'-align.json'));f=P/(root+'-check-raw.npz')
  if sha(f)!=r['check_sha']:raise ValueError('CHECK raw')
  Z=np.load(f);tr=np.load(P/(root+'-new-train-raw.npz'))if root=='kitten'else None;g=collections.defaultdict(dict)
  for x in r['rows']:g[x['split'],x['pair']][x['role']]=x
  for (split,oldpair),ev in g.items():
   if set(ev)!={0,1}:raise ValueError('pair')
   if split=='TRAIN'and root=='piper':
    for role,x in ev.items():
     if x['raw_sha']!=previous[oldpair,'clean',role]['raw_pcm_sha']:raise ValueError('exact Piper')
    arrays={(c,i):oldZ[previous[oldpair,c,i]['key']]for c in ('clean','white5')for i in (0,1)}
    for (c,i),y in arrays.items():
     if H(y)!=previous[oldpair,c,i]['pcm_sha']:raise ValueError('Piper PCM')
    dest='v1350';noise_sha=previous[oldpair,'white5',0]['noise_sha'];gain=previous[oldpair,'clean',0]['gain']
   else:
    raw=[]
    for role,x in ev.items():
     y=Z[x['key']]if split=='CHECK'else tr[x['source_raw_key']]
     if H(y)!=x['raw_sha']:raise ValueError('new raw')
     if split=='TRAIN':mismatch.append(dict(exact=x['raw_parity'],new=x['raw_samples'],old=x['old_samples'],max_lsb=x['max_abs_lsb_if_same_length']))
     raw.append(y)
    arrays,noise_sha,gain=make_pair(raw,np.random.SeedSequence([1352,pairno]));dest='check'if split=='CHECK'else'new_train'
   c=counts[split+'|'+root];c['pairs']+=1;c['qualified_pairs']+=int(all(x['qualified']for x in ev.values()))
   for role,x in ev.items():
    q0,q1=map(norm,x['qs']);where=[i for i,(a,b)in enumerate(zip(q0,q1))if a!=b]
    if len(q0)!=len(q1)or len(where)!=1:raise ValueError('minimal pair')
    for cond in ('clean','white5'):
     y=arrays[cond,role];key=f'{pairno}|{cond}|{role}'
     if dest=='v1350':key=previous[oldpair,cond,role]['key']
     elif dest=='check':check[key]=y
     else:new_train[key]=y
     c['views']+=1;c['qualified_views']+=int(x['qualified']);c['rails']+=int(np.any(abs(y.astype(np.int32))>=32767));sets[split].add(H(y))
     rows.append(dict(x,pair=pairno,original_pair=oldpair,condition=cond,pcm_key=key,pcm_source=dest,pcm_sha=H(y),samples=len(y),gain=gain,noise_sha=None if cond=='clean'else noise_sha,critical=where[0],mark_offset=3200))
   pairno+=1
 if sets['TRAIN']&sets['CHECK']:raise ValueError('split collision')
 fps={'new_train':P/'new-train-audio.npz','check':P/'check-audio.npz','v1350':oldfp};np.savez_compressed(fps['new_train'],**new_train);np.savez_compressed(fps['check'],**check)
 a=dict(scope='Piper exact re-render raw parity; Kitten actual new raw and native marks co-owned, no substitution of mismatching labels',sources={k:sha(v)for k,v in fps.items()},stats=counts,kitten_train_raw_exact=sum(x['exact']for x in mismatch),kitten_train_raw_total=len(mismatch),kitten_train_different_lengths=sum(x['new']!=x['old']for x in mismatch),kitten_train_max_lsb=max((x['max_lsb']for x in mismatch if x['max_lsb'] is not None),default=None),rows=rows)
 (P/'manifest.json').write_text(json.dumps(a,separators=(',',':'))+'\n');(P/'prepare-aggregate.json').write_text(json.dumps({k:v for k,v in a.items()if k!='rows'},indent=2)+'\n');print({k:v for k,v in a.items()if k!='rows'},flush=True)
if __name__=='__main__':main()
