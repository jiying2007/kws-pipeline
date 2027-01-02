"""Exact corpus/schedule boundary validation; no model fitting."""
from pathlib import Path
import json,hashlib,numpy as np,collections
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1362_sequence';J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest();norm=lambda q:tuple(x.rstrip('012')for x in q)
def main():
 old=J(R/'v1352_local_phone/manifest.json');W={w for r in old['rows']for w in r['words']};Q={norm(q)for r in old['rows']for q in r['qs']}
 for base in (R/'v1355_segmental',R/'v1356_ownership',R/'v1357_rerank',R/'v1358_partition',R/'v1360_adaptive',R/'v1361_factorial',V/'train',V/'check'):
  for r in J(base/'check-selection.json')['families']:W.update(r['words']);Q.update(norm(q)for q in r['phones'])
 total=0;noise_count=0;all_words=set();all_paths=set();all_pcm=set()
 for batch,expected in (('train',384),('train2',192)):
  s=J(P/batch/'check-selection.json');words={w for r in s['families']for w in r['words']};paths={norm(q)for r in s['families']for q in r['phones']};assert len(words)==len(paths)==expected//16 and not (words&W or paths&Q or words&all_words or paths&all_paths);all_words|=words;all_paths|=paths
  d=J(P/batch/'check-manifest.json');fp=P/batch/'check-audio.npz';assert sha(fp)==d['audio_sha'] and sha(P/batch/'check-selection.json')==d['selection_sha'];z=np.load(fp);ids={};noise=collections.defaultdict(set);qual=collections.defaultdict(dict)
  for r in d['rows']:
   k=tuple(r[x]for x in ('root','voice','carrier','family','condition','role'));assert k not in ids and r['split']=='TRAIN';ids[k]=r;assert H(z[r['pcm_key']])==r['pcm_sha'] and r['pcm_sha'] not in all_pcm;all_pcm.add(r['pcm_sha'])
   if r['condition']=='white5':noise[r['pair']].add(r['noise_sha'])
   if r['condition']=='clean':qual[r['pair']][r['role']]=r['qualified']
  assert len(ids)==expected and len(noise)==expected//4 and all(len(v)==1 for v in noise.values())
  pre=J(P/('preflight-receipt.json' if batch=='train' else 'preflight2-receipt.json'));assert all(pre['attempts'][w]for w in words)
  total+=len(ids);noise_count+=len(noise)
 a=J(P/'public-aggregate.json');S=J(P/'candidate-schedule.json');assert sha(P/'candidate-schedule.json')==a['candidate']['schedule_sha'];assert len(S)==192 and all(len(x)==6 for x in S)
 acc={x['pair']for x in J(P/'private-pair-receipt.json')['new']if x['family']in a['new']['complete_clean_families']};assert all(x['native'] and x['observer_clean']for x in J(P/'private-pair-receipt.json')['new']if x['pair']in acc)
 drew={k[1]for b in S for k,c,r in b if k[0]=='new_complete'};assert drew==acc
 for b in S:assert collections.Counter(r for k,c,r in b)=={'piper':3,'kitten':3}
 print('verified',total,'PCM/condition rows,',noise_count,'paired noise hashes,',len(acc),'strict new pair draws, all 192 matched schedule steps')
if __name__=='__main__':main()
