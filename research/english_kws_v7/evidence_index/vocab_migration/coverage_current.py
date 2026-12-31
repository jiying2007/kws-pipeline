from pathlib import Path
import json
from manifest_coverage import coverage
P=Path(__file__).resolve().parent;R=P.parent
r=[]
for f in ('v1320_grounded','v1324_context','v1325_factor_kd'):
 d=json.load(open(R/f/'design.json'))
 for x in d['rows']:
  if f=='v1324_context' and x['split']not in ('onset','full'):continue
  r.append(dict(x,split='held'if f=='v1325_factor_kd'else'train'))
z=coverage(r);(P/'coverage-aggregate.json').write_text(json.dumps(z,indent=2)+'\n');print(z)
