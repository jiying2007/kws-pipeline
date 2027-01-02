from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent;R=P.parent;S=P/'staging';S.mkdir(exist_ok=True);B=R/'v1356_ownership'/'staging';sys.path.insert(0,str(R/'v1316_foundation'))
from verify import validate_index,validate_history,verify_append,prefix_digest
J=lambda p:json.loads(p.read_text())
old=J(B/'index.json');pins=J(B/'history-pins.json');d=J(P/'record.json')
if d['id']!='V1357':raise ValueError('record')
pins['milestones'].append(dict(source_commit='043bc4f1c760dabe5563585d05e7295bbb54a6c5',record_count=len(old['records']),version_span=old['version_span'][:],prefix_sha256=prefix_digest(old['records'])))
x=J(B/'index.json');x['records'].append(d);x['version_span'][1]=1357
print(validate_index(x),validate_history(x,pins),verify_append(old,x))
for k,v in (('index.json',x),('history-pins.json',pins)):(S/k).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
(S/'README.md').write_text((B/'README.md').read_text()+'\n- [V1357 同窗全标签竞争分区](local_phone/rerank/RERANK.zh-CN.md)：精确排序和稀疏分区、新词误触下降仍未达标。\n')
