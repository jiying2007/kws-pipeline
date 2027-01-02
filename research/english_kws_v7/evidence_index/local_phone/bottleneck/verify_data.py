"""Frozen split, quota, provenance and native pair admission contracts."""
from pathlib import Path
import json,hashlib,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.loads(p.read_text());H=lambda x:hashlib.sha256(x.tobytes()).hexdigest();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();norm=lambda q:tuple(x.rstrip('012')for x in q)
def main():
 previous=J(R/'v1352_local_phone/manifest.json');words={w for r in previous['rows']for w in r['words']};paths={norm(q)for r in previous['rows']for q in r['qs']}
 for v in ('v1355_segmental','v1356_ownership','v1357_rerank','v1358_partition','v1360_adaptive','v1361_factorial'):
  for r in J(R/v/'check-selection.json')['families']:words.update(r['words']);paths.update(norm(q)for q in r['phones'])
 known=set();src=set();raw_hash=set();stats={}
 for split in ('train','check'):
  D=P/split;d=J(D/'check-manifest.json');s=J(D/'check-selection.json');fp=D/'check-audio.npz';assert sha(fp)==d['audio_sha'] and sha(D/'check-selection.json')==d['selection_sha'];Z=np.load(fp);g=collections.defaultdict(dict);h=set();nq={norm(q)for r in s['families']for q in r['phones']};nw={w for r in s['families']for w in r['words']};assert len(nw)==len(nq)==12 and not nw&words and not nq&paths;words|=nw;paths|=nq
  for r in d['rows']:
   k=tuple(r[x]for x in ('root','voice','carrier','family','role','condition'));assert k not in h;h.add(k);assert r['split']==split.upper();y=Z[r['pcm_key']];assert H(y)==r['pcm_sha'] and r['pcm_sha'] not in known;known.add(r['pcm_sha'])
   if r['condition']=='clean':g[r['pair']][r['role']]=bool(r['qualified'])
  assert len(h)==192 and len(g)==48 and all(set(v)=={0,1}for v in g.values())
  stats[split]=dict(views=len(h),pairs=len(g),qualified_pairs=sum(all(v.values())for v in g.values()),word_count=len(nw),path_count=len(nq),source_set=sorted({(r['root'],r['source'])for r in d['rows']}))
  s0=set(tuple(v)for v in stats[split]['source_set']);assert not src&s0;src|=s0
 f=J(P/'feature-receipt.json');g=J(P/'long-feature-receipt.json');assert f==g and f['crossed_accepted']==stats['train']['qualified_pairs'];assert all('check' not in r['key']for r in f['rows'])
 for arm in ('dense','sequence'):
  a=J(P/(arm+'-fit.json'));b=J(P/(arm+'_long-fit.json'));assert a['sha']==sha(P/(arm+'-model.pt')) and b['sha']==sha(P/(arm+'_long-model.pt')) and b['resume']==a['sha'] and a['feature_sha']==sha(P/'feature-receipt.json') and b['feature_sha']==sha(P/'long-feature-receipt.json') and a['schedule_sha']==sha(P/'schedule.json') and b['schedule_sha']==sha(P/'long-schedule.json')
  assert a['updates']==192 and b['total_updates']==768
 print(stats,'all checkpoint bindings verified')
 (P/'split-aggregate.json').write_text(json.dumps(dict(scope='TRAIN and CHECK full crossing, separate words/paths/local source IDs and PCM hashes, exact feature and schedule receipts',splits=stats,training_groups=f['groups'],query_bank=f['query_bank']),indent=2)+'\n')
if __name__=='__main__':main()
