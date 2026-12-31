import json,hashlib,collections
from pathlib import Path
import numpy as np
from reciprocity import paired_scores
P=Path(__file__).resolve().parent;A=P.parent/'v1319_lexical';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
D=J(A/'board.json');board={r['key']:r for r in D['rows']};assert len(board)==384
R=J(A/'w2v-receipt.json');Z=np.load(A/'w2v-post.npz');assert sha(A/'w2v-post.npz')==R['archive_sha'];W=J(A/'whisper-receipt.json');Q=np.load(A/'whisper-tokens.npz');assert sha(A/'whisper-tokens.npz')==W['archive_sha']
w={}
for r in W['rows']:
 k=r['key'];assert H(Q[k])==r['token_sha'] and r['pcm_sha']==board[k]['pcm_sha'];w[k]=r
g=collections.defaultdict(dict)
for r in R['rows']:
 k=r['key'];d=board[k];assert H(Z[k])==r['logit_sha'] and r['pcm_sha']==d['pcm_sha']
 assert r['relative']==(r['score']>r['foil_score']);pair=(d['arm'],d['condition'],d['contrast'],d['family'],d['source'],d['carrier']);assert d['role']not in g[pair];g[pair][d['role']]=dict(r,whisper=w[k])
assert len(g)==192 and all(set(x)=={0,1}for x in g.values())
rows=[]
for k,p in g.items():
 arm,cond,contrast,family,source,carrier=k;a,b=p[0],p[1];d=paired_scores(a,b)
 # Positional and unconstrained lexical body are explicitly separate.
 def status(r):
  if r['body_correct']:return'body'
  if r['body_foil']:return'foil'
  if r['strict_other']:return'other'
  return'unanchored'
 rows.append(dict(arm=arm,condition=cond,contrast=contrast,family=family,source=source,carrier=carrier,**d,open_A=status(a),open_B=status(b),joint_pos_A=a['body_correct']and a['whisper']['body_correct'],joint_pos_B=b['body_correct']and b['whisper']['body_correct']))
def summarize(x):
 return dict(pairs=len(x),reciprocal=sum(r['reciprocal']for r in x),complete=sum(r['complete']for r in x),both_A=sum(r['both_A']for r in x),both_B=sum(r['both_B']for r in x),
 median_delta=float(np.median([r['delta']for r in x])),median_midpoint=float(np.median([r['midpoint']for r in x])),
 roleA=collections.Counter(r['open_A']for r in x),roleB=collections.Counter(r['open_B']for r in x),joint_pos=sum(r['joint_pos_A']+r['joint_pos_B']for r in x),joint_pos_pairs=sum(r['joint_pos_A']and r['joint_pos_B']for r in x))
out={}
for arm in ('legacy','legacy_pad','text_nopad','text'):
 for cond in ('clean','5dB'):
  for c in ('all','VB','RM','SZ'):
   for carrier in ('all',0,1):
    x=[r for r in rows if r['arm']==arm and r['condition']==cond and(c=='all'or r['contrast']==c)and(carrier=='all'or r['carrier']==carrier)]
    out['|'.join(map(str,(arm,cond,c,carrier)))]=summarize(x)
d=dict(scope='Retrospective same-utterance exact full transcript scores with A/B carrier shared; no new inference, no lexical LM fit, variable render timings. Dual-position agreement = both strict carrier/body, not PCM localization.',base='b5ad16ac5295705b48659e1b07eb5436d2ef5ff6',pairs=len(rows),aggregate=out)
(P/'result.json').write_text(json.dumps(d,indent=2)+'\n')
for k,r in out.items():
 if k.endswith('|all|all')or k.endswith('|VB|all'):print(k,r)
