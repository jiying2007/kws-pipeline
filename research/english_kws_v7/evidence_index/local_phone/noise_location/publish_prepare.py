from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent;R=P.parent;S=P/'staging';S.mkdir(exist_ok=True);B=R/'v1353_alignment'/'staging';sys.path.insert(0,str(R/'v1316_foundation'))
from verify import validate_index,validate_history,verify_append,prefix_digest
J=lambda p:json.loads(p.read_text())
old=J(B/'index.json');pins=J(B/'history-pins.json');d=J(P/'record.json')
if d['id']!='V1354':raise ValueError('record')
pins['milestones'].append(dict(source_commit='f9134ea4d125b6bf395bf3ba4cd6666b523bf478',record_count=len(old['records']),version_span=old['version_span'][:],prefix_sha256=prefix_digest(old['records'])))
x=J(B/'index.json');x['records'].append(d);x['version_span'][1]=1354
print(validate_index(x),validate_history(x,pins),verify_append(old,x))
for k,v in (('index.json',x),('history-pins.json',pins)):(S/k).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
(S/'README.md').write_text((B/'README.md').read_text()+'\n- [V1354 同波形互补噪声和同能量频谱对照](local_phone/noise_location/NOISE_LOCATION.zh-CN.md)：实际独立观察器和四学生的体内/外、sham、频带干预；科研诊断，不晋升。\n')
