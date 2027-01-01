"""Append a new immutable aggregate record after actual evidence is complete."""
from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent;R=P.parent;S=P/'staging';S.mkdir(exist_ok=True);B=R/'v1352_local_phone'/'staging';sys.path.insert(0,str(R/'v1316_foundation'))
from verify import validate_index,validate_history,verify_append,prefix_digest
J=lambda p:json.loads(p.read_text())
old=J(B/'index.json');pins=J(B/'history-pins.json');d=J(P/'record.json')
if d['id']!='V1353':raise ValueError('unexpected record')
pins['milestones'].append(dict(source_commit='693d059a812b1cb4dadf662f4877dd854ab48f47',record_count=len(old['records']),version_span=old['version_span'][:],prefix_sha256=prefix_digest(old['records'])))
x=J(B/'index.json');x['records'].append(d);x['version_span'][1]=1353
print(validate_index(x),validate_history(x,pins),verify_append(old,x))
for k,v in (('index.json',x),('history-pins.json',pins)):(S/k).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
(S/'README.md').write_text((B/'README.md').read_text()+'\n- [V1353 独立词级观察器与直接因果phone路径](local_phone/alignment/ALIGNMENT.zh-CN.md)：重新冻结观察器和四编码器，实际开放CAL，拒绝晋升。\n')
