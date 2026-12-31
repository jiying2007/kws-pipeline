"""Post-hoc token-time corroboration of the fixed, predeclared TDT subset."""
import json,collections,itertools
from pathlib import Path
from metrics import words,located
from tdt_spans import word_spans
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));D=J(P/'board.json');lookup={r['key']:r for r in D['rows']};T=J(P/'tdt-receipt.json');R=J(P/'result.json')
W={r['key']:r for r in J(P/'w2v-receipt.json')['rows']};H={r['key']:r for r in J(P/'whisper-receipt.json')['rows']};Pp={r['key']:r for r in J(P/'phone-receipt.json')['rows']};rows={}
extra=P/'tdt-noise-mask-receipt.json'
if extra.exists():T['rows']+=J(extra)['rows']
for q in T['rows']:
 r=lookup[q['key']];sp=word_spans(q['tokens'],q['timestamps'],q['durations']);same=[x['word']for x in sp]==words(q['decoded'])
 isloc=same and located(sp,r['body'],r['body_interval']);v=dict(r,**{k:v for k,v in q.items()if k not in r},located=isloc,token_text_matches=same,tdt_spans=sp,tdt_and_whisper_loc=q['unique_body']and isloc and H[r['key']]['unique_body'],tdt_and_phone_loc=q['unique_body']and isloc and r['key']in Pp and Pp[r['key']]['body_unique']and Pp[r['key']]['located'])
 rows[r['key']]=v
out={}
for root,cond,arm in itertools.product(('all','kitten','piper'),('clean','5dB'),('original','body_absent','carrier_sham')):
 a=[r for r in rows.values()if r['condition']==cond and r['arm']==arm and(root=='all'or r['root']==root)]
 if not a:continue
 g=collections.defaultdict(list)
 for r in a:g[r['pair']].append(r)
 out['|'.join((root,cond,arm))]=dict(n=len(a),located=sum(r['located']and r['unique_body']for r in a),text_agreement=sum(r['token_text_matches']for r in a),tdt_whisper_loc=sum(r['tdt_and_whisper_loc']for r in a),tdt_phone_loc=sum(r['tdt_and_phone_loc']for r in a),pair_tdt_whisper_loc=sum(all(r['tdt_and_whisper_loc']for r in v)for v in g.values()),pair_tdt_loc=sum(all(r['unique_body']and r['located']for r in v)for v in g.values()))
groups=collections.defaultdict(dict)
for r in rows.values():
 groups[r['condition'],r['pair'],r['role']][r['arm']]=r
a=[]
for k,g in groups.items():
 if not set(g)=={'original','carrier_sham','body_absent'}:continue
 o,s,b=[g[a]for a in ('original','carrier_sham','body_absent')]
 absent=not(set(words(b['decoded']))&{b['body'],b['foil_body']})
 a.append(dict(condition=k[0],pair=k[1],role=k[2],tdt_grounded=o['unique_body']and o['located']and s['unique_body']and s['located']and absent,tdt_whisper_grounded=o['tdt_and_whisper_loc']and s['tdt_and_whisper_loc']and absent and not(set(words(H[b['key']]['decoded']))&{b['body'],b['foil_body']})))
R['tdt']['timing']=out;R['tdt']['grounded_by_condition']={c:dict(n=len(z),tdt_grounded=sum(r['tdt_grounded']for r in z),tdt_whisper_grounded=sum(r['tdt_whisper_grounded']for r in z),scope='Common predeclared mask set. Approx token times from full-context transducer, compared to native mark proposal.')for c in ('clean','5dB')if (z:=[r for r in a if r['condition']==c])};R['tdt'].pop('grounded_clean',None)
(P/'result.json').write_text(json.dumps(R,indent=2)+'\n')
print('timing',out);print('grounded',R['tdt']['grounded_by_condition'])
