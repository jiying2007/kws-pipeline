import json,collections,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';sys.path.insert(0,str(R))
from tdt_spans import word_spans
from metrics import located,words
J=lambda p:json.load(open(p));b={r['key']:r for r in J(P/'board.json')['rows']};g=collections.defaultdict(list)
equiv={'heel':{'heel','heal'},'tease':{'tease','tees','teas'}}
for a in J(P/'tdt-receipt.json')['rows']:
 r=b[a['key']];own=equiv.get(r['body'],{r['body']});foil=equiv.get(r['foil_body'],{r['foil_body']});sp=word_spans(a['tokens'],a['timestamps'],a['durations'])if a['tokens']and len(a['tokens'])==len(a['timestamps'])==len(a['durations'])else [];ww=words(a['decoded'])
 ok=sum(w in own for w in ww)==1 and not any(w in foil for w in ww);loc=bool(sp)and [z['word']for z in sp]==ww and any(located(sp,w,r['body_interval'])for w in own)
 for k in (r['condition']+'|all',r['condition']+'|'+r['split']):g[k].append((r,ok and loc,a['unique_body'] and a['located']))
out={}
for k,rr in g.items():
 p=collections.defaultdict(list)
 for r,a,z in rr:p[r['pair']].append(a)
 out[k]=dict(n=len(rr),exact_located=sum(z for r,a,z in rr),homophone_equiv_located=sum(a for r,a,z in rr),complete_equiv=sum(all(a)for a in p.values()))
(P/'tdt-homophone-aggregate.json').write_text(json.dumps(dict(scope='Limited standard English spelling aliases heel/heal and tease/tees/teas separately reported; not acoustic truth, no label changes.',aggregate=out),indent=2)+'\n');print(out)
