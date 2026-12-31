import json,hashlib,collections
from pathlib import Path
import numpy as np
from metrics import words,evidence
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];lookup={r['key']:r for r in D['rows']};groups=collections.defaultdict(dict);snr=[]
for r in D['rows']:
 k=r['key'];assert H(Z[k])==r['pcm_sha'];groups[r['i'],r['arm']][r['condition']]=r
for p in groups.values():
 a=Z[p['clean']['key']].astype(float);b=Z[p['5dB']['key']].astype(float);sl=slice(3200,3200+p['clean']['samples']);snr.append(20*np.log10(np.linalg.norm(a[sl])/np.linalg.norm((b-a)[sl])))
clean=[r for r in D['rows']if r['condition']=='clean'];assert len(clean)==192
matched=0;pad_changed=0;pad_dur=[];clipping=sum((abs(Z[r['key']].astype(int))>=32767).sum()for r in D['rows'])
for i in range(48):
 rr={r['arm']:r for r in clean if r['i']==i}
 if rr['text']['same_symbols']:
  for cond in ('clean','5dB'):
   for a,b in [('legacy','text_nopad'),('legacy_pad','text')]:
    assert groups[i,a][cond]['pcm_sha']==groups[i,b][cond]['pcm_sha'];matched+=1
 if rr['legacy']['origin_sha']!=rr['legacy_pad']['origin_sha']:pad_changed+=1
 pad_dur.append(rr['legacy_pad']['samples']-rr['legacy']['samples'])
def aggregate(rows,mode):
 out={}
 for arm in ('legacy','legacy_pad','text_nopad','text'):
  for cond in ('clean','5dB'):
   for contrast in ('all','VB','RM','SZ'):
    for carrier in ('all',0,1):
     rr=[r for r in rows if r['arm']==arm and r['condition']==cond and (contrast=='all'or r['contrast']==contrast)and(carrier=='all'or r['carrier']==carrier)]
     if not rr:continue
     g=collections.defaultdict(dict)
     for r in rr:
      g[r['family'],r['source'],r['carrier']][r['role']]=r
     assert all(set(v)=={0,1}for v in g.values())
     keys=('body_unique_clear','body_unique_foil','full_exact')if mode=='phone'else('sentence_exact','body_correct','body_foil','carrier_anchored','body_unscored','body_unique_clear','body_unique_foil','relative')if mode=='w2v'else('sentence_exact','body_correct','body_foil','carrier_anchored','body_unscored','body_unique_clear','body_unique_foil')
     a={k:sum(bool(r[k])for r in rr)for k in keys};a['n']=len(rr);a['pairs']=len(g);a['role']={str(i):{k:sum(r['role']==i and bool(r[k])for r in rr)for k in keys}for i in (0,1)}
     for k in ('body_unique_clear','sentence_exact','relative','full_exact'):
      if k in keys:a['paired_'+k]=sum(all(bool(r[k])for r in v.values())for v in g.values())
     out['|'.join(map(str,(arm,cond,contrast,carrier)))]=a
 return out
models={};actual=0;by_model={}
for mode,file,data in [('w2v','w2v-receipt.json','w2v-post.npz'),('whisper','whisper-receipt.json','whisper-tokens.npz'),('phone','phone-receipt.json','phone-post.npz')]:
 rec=J(P/file);Q=np.load(P/data);assert sha(P/data)==rec['archive_sha'];actual+=rec['actual_examples'];rows=[]
 for a in rec['rows']:
  k=a['key'];r=lookup[k];assert r['pcm_sha']==a['pcm_sha'];field='posterior_sha'if mode=='phone'else 'logit_sha'if mode=='w2v'else 'token_sha';assert H(Q[k])==a[field]
  if mode=='phone':a=dict(a,body_unique_clear=a['body_unique']and not a['foil_unique'],body_unique_foil=a['foil_unique']and not a['body_unique'])
  else:
   assert all(a[k]==v for k,v in evidence(a['decoded'],r['expected'],r['foil']).items())
   p=words(a['decoded']);a=dict(a,body_unique_clear=p.count(r['body'])==1 and r['foil_body']not in p,body_unique_foil=p.count(r['foil_body'])==1 and r['body']not in p)
  if mode=='whisper':
   seq=Q[k];a['eos']=int(seq[-1])==50256;a['tokens']=len(seq)
  rows.append(dict(r,**{x:v for x,v in a.items()if x not in r}))
 models[mode]=dict(actual=rec['actual_examples'],model_sha=rec['model_sha'],scope=rec['scope'],metrics=aggregate(rows,mode))
 if mode=='whisper':models[mode]['no_eos']=sum(not r['eos']for r in rows);models[mode]['max_token_length']=max(r['tokens']for r in rows)
 by_model[mode]={r['key']:r for r in rows}
# On identical waveform controls, verify free transcripts and scores don't vary by arm.
neg_controls={}
for mode,rr in by_model.items():
 dif=0;n=0
 for i in range(48):
  a=groups[i,'text']['clean']
  if not a['same_symbols']:continue
  for c in ('clean','5dB'):
   for x,y in [('legacy','text_nopad'),('legacy_pad','text')]:
    k,l=f'{i}|{x}|{c}',f'{i}|{y}|{c}'
    if k not in rr or l not in rr:continue
    n+=1;dif+=rr[k]['decoded']!=rr[l]['decoded']
 neg_controls[mode]=dict(n=n,different_free_decode=dif)
# Joint independent lexical observer qualified pair. Same language prior, not pronunciation truth.
joint={}
ww,hh=by_model['w2v'],by_model['whisper']
for arm in ('legacy','legacy_pad','text_nopad','text'):
 for cond in ('clean','5dB'):
  for ct in ('all','VB'):
   q=[r for r in D['rows']if r['arm']==arm and r['condition']==cond and (ct=='all'or r['contrast']==ct)]
   g=collections.defaultdict(list)
   for r in q:g[r['family'],r['source'],r['carrier']].append(ww[r['key']]['body_unique_clear'] and hh[r['key']]['body_unique_clear'])
   joint[arm+'|'+cond+'|'+ct]=dict(n=len(q),joint_clear=sum(sum(x)for x in g.values()),pairs=len(g),complete=sum(all(x)for x in g.values()))
marks=J(P/'mark-receipt.json');marks_result=dict(actual=marks['actual_examples'],max_pcm_lsb=max(r['max_pcm_lsb']for r in marks['rows']),max_float_error=max(r['max_float_error']for r in marks['rows']))
mmap={(r['i'],r['arm']):r for r in marks['rows']}
deltas=[sum(mmap[i,'legacy_pad']['span'])/2-sum(mmap[i,'legacy']['span'])/2 for i in range(48)];marks_result['pad_span_shift_samples']=dict(min=float(min(deltas)),median=float(np.median(deltas)),max=float(max(deltas)))
# Within-base contrasts and family-block bootstrap; duplicate arms are not independent.
effects={}
rng=np.random.default_rng(1319)
for mode,rr in by_model.items():
 for cond in ('clean','5dB'):
  for name,a,b in [('pad_legacy','legacy','legacy_pad'),('pad_text','text_nopad','text'),('g2p_nopad','legacy','text_nopad'),('g2p_pad','legacy_pad','text'),('combined','legacy','text')]:
   fam=collections.defaultdict(list);changes=[]
   for i in range(48):
    k=f'{i}|{a}|{cond}';l=f'{i}|{b}|{cond}'
    if k not in rr or l not in rr:continue
    x,y=rr[k],rr[l];delta=int(y['body_unique_clear'])-int(x['body_unique_clear']);fam[x['family']].append(delta);changes.append(delta)
   if changes:
    family_means=np.array([np.mean(v)for v in fam.values()]);samples=family_means[rng.integers(0,len(family_means),(5000,len(family_means)))].mean(1)
    effects['|'.join((mode,cond,name))]=dict(n=len(changes),gains=sum(v>0 for v in changes),losses=sum(v<0 for v in changes),net=sum(changes),family_mean_delta=float(family_means.mean()),family_bootstrap_95=[float(x)for x in np.quantile(samples,[.025,.975])])
result=dict(effects=effects,source_count=48,render_count=192,unique_clean=len({r['origin_sha']for r in clean}),condition_count=len(D['rows']),same_id_pcm_controls=matched,pad_changed=pad_changed,pad_duration_samples=[min(pad_dur),float(np.median(pad_dur)),max(pad_dur)],actual_snr_minmax=[float(min(snr)),float(max(snr))],rail_clipping=int(clipping),models=models,joint=joint,negative_controls=neg_controls,marks=marks_result,actual_observer_examples=actual)
(P/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print({k:v for k,v in result.items()if k not in ('models','joint')})
for mode,m in models.items():
 print(mode)
 for k,v in m['metrics'].items():
  if k.endswith('|all|all'):print(k,v.get('sentence_exact',v.get('full_exact')),v['body_unique_clear'],v['paired_body_unique_clear'],v.get('relative'),v['n'])
print('JOINT',joint)
