"""Free native decoder on cached encoded held features, spelling aliases separate."""
import json,collections,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';sys.path.insert(0,str(R))
from tdt_spans import word_spans
from metrics import evidence,located,words
J=lambda p:json.load(open(p));b={r['id']:r for r in J(P/'manifest.json')['rows']};g=collections.defaultdict(list);rows=[]
equiv={'hair':{'hair','hare'},'fair':{'fair','fare'},'hose':{'hose','hoes'},'rose':{'rose','rows'},'throne':{'throne','thrown'}}
for a in J(P/'tdt-feature-receipt.json')['rows']:
 if not a['dataset'].startswith('held'):continue
 r=b[a['id']];v=a['decoded'];ts=[t*.08 for t in v['frame_indices']];ds=[t*.08 for t in v['durations']];tok=[s.replace('▁',' ')for s in v['tokens']];sp=word_spans(tok,ts,ds)if tok else []
 ww=words(v['decoded']);own=equiv.get(r['body'],{r['body']});foil=equiv.get(r['foil_body'],{r['foil_body']});ev=evidence(v['decoded'],r['expected'],r['foil'])
 exact=bool(ev['unique_body'] and sp and [z['word']for z in sp]==ww and located(sp,r['body'],r['body_interval']))
 ok=sum(w in own for w in ww)==1 and not any(w in foil for w in ww);loc=bool(sp)and [z['word']for z in sp]==ww and any(located(sp,w,r['body_interval'])for w in own);eq=bool(ok and loc)
 z=dict(id=r['id'],dataset=r['dataset'],condition=r['condition'],pair=r['pair'],role=r['role'],root=r['root'],exact_located=exact,equivalent_located=eq,decoded=v['decoded'],tokens=tok,timestamps=ts,durations=ds)
 rows.append(z)
 for k in (r['condition']+'|all',r['condition']+'|'+r['dataset']):g[k].append(z)
out={}
for k,rr in g.items():
 p=collections.defaultdict(list)
 for a in rr:p[a['pair']].append(a)
 assert all(len(v)==2 and {x['role']for x in v}=={0,1}for v in p.values())
 out[k]=dict(n=len(rr),exact_located=sum(a['exact_located']for a in rr),homophone_equiv_located=sum(a['equivalent_located']for a in rr),complete_equiv=sum(all(x['equivalent_located']for x in a)for a in p.values()))
(P/'tdt-decode-receipt.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
(P/'tdt-decode-aggregate.json').write_text(json.dumps(dict(scope='Native TDT cached encoder + decoder/joiner free search; not independent of TDT features. Standard spelling aliases separate, timestamps nominal decoder offsets not actual runtime release.',actual=len(rows),aggregate=out),indent=2)+'\n');print(out)
