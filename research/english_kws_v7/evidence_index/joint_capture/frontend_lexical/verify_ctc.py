"""Verify cached Torch CTC path likelihood against independent exact forward recursion."""
import json,hashlib
from pathlib import Path
import numpy as np
from ctc_sequence import log_probability
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));v=J(P/'assets/w2v/vocab.json');blank=v['<pad>'];d=J(P/'w2v-receipt.json');lookup={r['key']:r for r in J(P/'board.json')['rows']};z=np.load(P/'w2v-post.npz');assert hashlib.file_digest(open(P/'w2v-post.npz','rb'),'sha256').hexdigest()==d['archive_sha']
# Bounded 48 balanced condition cases, both correct and foil.
errors=[];rows=[]
for r in d['rows']:
 k=r['key'];a=lookup[k]
 if a['condition']!='5dB' or a['arm']!='text':continue
 l=z[k];assert hashlib.sha256(l.tobytes()).hexdigest()==r['logit_sha']
 seq=lambda s:[v[c]for c in s.upper().replace(' ','|')]
 u=log_probability(l,seq(a['expected']),blank);f=log_probability(l,seq(a['foil']),blank);err=max(abs(u-r['score']),abs(f-r['foil_score']));assert err<.002,(k,err)
 errors.append(err);rows.append(dict(key=k,correct=u,foil=f,error=err))
assert len(rows)==48
(P/'ctc-parity.json').write_text(json.dumps(dict(actual_paths=2*len(rows),max_abs_error=max(errors),rows=rows),indent=2)+'\n');print(len(rows)*2,max(errors))
