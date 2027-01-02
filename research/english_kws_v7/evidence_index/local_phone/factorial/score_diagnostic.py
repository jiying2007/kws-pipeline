"""Separate local discriminability, absolute raw identity and conditional loss.
No new weights or thresholds selected using this diagnostic.
"""
from pathlib import Path
import json,collections,numpy as np,math
P=Path(__file__).resolve().parent;J=lambda p:json.loads(p.read_text())
def main():
 d=J(P/'student-receipt.json');g=collections.defaultdict(list)
 for r in d['body']:
  for k in (r['root']+'|'+r['condition'],f"{r['root']}|{r['voice']}|{r['carrier']}|{r['condition']}"):
   g[k].append(r)
 out={}
 for k,v in g.items():
  a=[r['body']for r in v if r['body']is not None];z=np.array([[r['raw'],r['conditional'],r['raw']-r['conditional'],r['raw']-r['foil'],r['raw']-max(r['foil'],r['other'])]for r in a]);out[k]=dict(rows=len(v),valid=len(a),median_log_scores=np.median(z,axis=0).tolist(),relative_open=int((z[:,4]>0).sum()),raw_open=int(((z[:,4]>0)&(z[:,0]>=math.log(.2))).sum()),conditional_open=int(((z[:,4]>0)&(z[:,1]>=math.log(.2))).sum()))
 (P/'score-aggregate.json').write_text(json.dumps(dict(scope='fixed nominal body; raw and conditional support at predeclared .2; diagnostics never fit',columns=['raw','conditional','difference','foil_margin','open_margin'],groups=out),indent=2)+'\n')
 for k,v in out.items():
  if len(k.split('|'))==2:print(k,v)
if __name__=='__main__':main()
