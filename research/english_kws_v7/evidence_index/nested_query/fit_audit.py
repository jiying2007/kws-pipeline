"""Same fixed TRAIN sample, no fitting or CHECK-dependent decisions."""
import json,collections
from pathlib import Path
import torch,numpy as np
from local_model import Local
from local_data import targets,sha
from local_train import load
P=Path(__file__).resolve().parent

def main():
 torch.set_num_threads(1);d,X=load();fit=json.loads((P/'local-fit.json').read_text());source={k:[]for k in ('clean','white5','white10')}
 for r in d['rows']:
  if r['split']=='TRAIN':source[r['condition']].append(r)
 rr=[];rng=np.random.default_rng(1339)
 for cond,a in source.items():rr.extend(a[i]for i in sorted(rng.choice(len(a),32,replace=False)))
 out={}
 for arm,t in fit['arms'].items():
  m=Local().eval();p=P/(arm+'-local.pt');assert sha(p)==t['model_sha'];m.load_state_dict(torch.load(p,weights_only=True));counts=collections.defaultdict(lambda:np.zeros((2,40),int))
  with torch.no_grad():
   for r in rr:
    y=targets(r['marks'],r['frames'],0);a=y.argmax(1);b=m(torch.tensor(X[r['key']])[None])[0].argmax(-1).numpy();v=a!=39;c=counts[r['condition']];c[0]+=np.bincount(a[v],minlength=40);c[1]+=np.bincount(a[v&(a==b)],minlength=40)
  out[arm]={k:dict(frames=int(c[0].sum()),correct=int(c[1].sum()),macro=float(np.mean(c[1,c[0]>0]/c[0,c[0]>0])))for k,c in counts.items()}
 (P/'local-fit-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
