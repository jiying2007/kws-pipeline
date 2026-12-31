import json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';q=[]
for root in ('kitten','piper'):
 a=np.load(P/(root+'-renders.npz'));b=np.load(R/(root+'-renders.npz'));d=json.load(open(P/(root+'-renders.json')))['rows']
 for r in d:
  if r['voice_new']or r['carrier_new']:continue
  x=a[r['key']].astype(float);y=b[str(r['train_reference_id'])].astype(float);assert len(x)==len(y)
  q.append(dict(root=root,body=r['body'],max_lsb=float(np.max(abs(x-y))),rms_lsb=float(np.sqrt(np.mean((x-y)**2))),correlation=float(np.corrcoef(x,y)[0,1])))
(P/'replay-check.json').write_text(json.dumps(q,indent=2)+'\n')
