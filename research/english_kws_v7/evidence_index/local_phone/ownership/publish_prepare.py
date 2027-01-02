from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent;R=P.parent;S=P/'staging';S.mkdir(exist_ok=True);B=R/'v1355_segmental'/'staging';sys.path.insert(0,str(R/'v1316_foundation'))
from verify import validate_index,validate_history,verify_append,prefix_digest
J=lambda p:json.loads(p.read_text())
old=J(B/'index.json');pins=J(B/'history-pins.json');d=J(P/'record.json')
if d['id']!='V1356':raise ValueError('record')
pins['milestones'].append(dict(source_commit='b5f1e62be7d99fdbc6da4035642adf1f1bd2bd40',record_count=len(old['records']),version_span=old['version_span'][:],prefix_sha256=prefix_digest(old['records'])))
x=J(B/'index.json');x['records'].append(d);x['version_span'][1]=1356
print(validate_index(x),validate_history(x,pins),verify_append(old,x))
for k,v in (('index.json',x),('history-pins.json',pins)):(S/k).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
(S/'README.md').write_text((B/'README.md').read_text()+'\n- [V1356 同窗占用竞争与多窗hard-negative](local_phone/ownership/OWNERSHIP.zh-CN.md)：384更新、691056连续评分；误触下降仍不达标。\n')
