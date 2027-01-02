"""Check independent board and frozen matched training identity."""
from pathlib import Path
import json,hashlib,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest();norm=lambda q:tuple(x.rstrip('012')for x in q)
def main():
 old=J(R/'v1352_local_phone/manifest.json');W={w for r in old['rows']for w in r['words']};Q={norm(q)for r in old['rows']for q in r['qs']}
 for base in (R/'v1355_segmental',R/'v1356_ownership',R/'v1357_rerank',R/'v1358_partition',R/'v1360_adaptive',R/'v1361_factorial',R/'v1362_sequence/train',R/'v1362_sequence/check',R/'v1364_admission/train',R/'v1364_admission/train2',R/'v1365_margin/check'):
  for r in J(base/'check-selection.json')['families']:W.update(r['words']);Q.update(norm(q)for q in r['phones'])
 d=J(P/'check/check-manifest.json');s=J(P/'check/check-selection.json');fp=P/'check/check-audio.npz';assert sha(fp)==d['audio_sha'] and sha(P/'check/check-selection.json')==d['selection_sha'];Z=np.load(fp);words={w for r in s['families']for w in r['words']};paths={norm(q)for r in s['families']for q in r['phones']};assert len(words)==len(paths)==24 and not words&W and not paths&Q
 ids=set();pcm=set();sources=set()
 for r in d['rows']:
  k=tuple(r[x]for x in ('root','voice','carrier','family','condition','role'));assert k not in ids and r['split']=='CHECK';ids.add(k);assert H(Z[r['pcm_key']])==r['pcm_sha'];pcm.add(r['pcm_sha']);sources.add((r['root'],r['source']))
 assert len(ids)==384 and len(pcm)==384 and len(sources)==4
 f=J(P/'feature-receipt.json');assert len(f['rows'])==573*4 and not {r['pcm_sha']for r in f['rows']}&pcm
 oldtrain={str((r['root'],r['source']))for r in old['rows']if r['split']=='TRAIN'};assert not {str(x)for x in sources}&oldtrain
 for base in (R/'v1362_sequence/train',R/'v1364_admission/train',R/'v1364_admission/train2'):
  assert not sources&{(r['root'],r['source'])for r in J(base/'check-manifest.json')['rows']}
 sh=sha(P/'schedule.json');assert sh=='09894cfb710f4f194872a3f8df0162a7563389807b7762cb5cd9838b5bcca916';S=J(P/'schedule.json');assert len(S)==192 and len({tuple(k)for b in S for k,c,r in b})==573
 counts=[];initial=set()
 for a in ('raw','joint','factor'):
  f0=J(P/(a+'-fit.json'));assert f0['sha']==sha(P/(a+'-model.pt'))and f0['schedule_sha']==sh and f0['feature_sha']==sha(P/'feature-receipt.json') and f0['updates']==192;counts.append(f0['counts']);initial.add(f0['init_sha']);assert f0['init_max_error']<1e-4
 assert len(initial)==1
 assert all(c['examples']==2304 and c['valid_frames']==counts[0]['valid_frames'] and c['critical_supported']==counts[0]['critical_supported']for c in counts)
 out=dict(check_origins=192,check_views=len(ids),fresh_words=len(words),fresh_paths=len(paths),check_source_count=len(sources),train_pairs=573,train_views=len(f['rows']),schedule_sha=sh,actual_samples=counts[0]['examples'],critical_supported=counts[0]['critical_supported'],scope='lexical, PCM and source separation; TRAIN receipts matches actual 3 arms')
 (P/'split-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
