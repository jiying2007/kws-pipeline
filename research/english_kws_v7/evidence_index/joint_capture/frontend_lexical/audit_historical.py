"""Read existing Piper input-ID receipts without rewriting recorded experiments."""
import json,hashlib,pathlib,collections
P=pathlib.Path(__file__).resolve().parent;R=P.parent;result={}
for path in ['v1308_pairs/renders.json','v1317_new_roots/piper-renders.json','v1318_landmarks/piper-renders.json']:
 p=R/path;d=json.load(p.open());rows=d['rows'];result[path]=dict(rows=len(rows),starts_bos_pad=sum(r['ids'][:2]==[1,0]for r in rows),starts_bos_without_pad=sum(r['ids'][0]==1 and r['ids'][1]!=0 for r in rows),source_sha=hashlib.sha256(p.read_bytes()).hexdigest(),prefix_counts={str(k):v for k,v in collections.Counter(tuple(r['ids'][:2])for r in rows).items()})
(P/'historical-id-audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
