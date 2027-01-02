"""Paired event-level readout, fixed cuts, no tuning or promotion."""
from pathlib import Path
import sys,json,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text())
def main():
 arms=('baseline','static','adaptive');d={a:J(P/(a+'-receipt.json'))for a in arms};Z={a:np.load(P/(a+'-trace.npz'))for a in arms};out={}
 for th in (.1,.125,.15,.2,.275,.4):
  s={a:set()for a in arms};ct={a:collections.Counter()for a in arms}
  for k,r in d['baseline']['streams'].items():
   for a in arms:
    rr=d[a]['streams'][k];assert rr==r
    ev=callbacks(Z[a][k+'|bg_phone'],Z[a][k+'|ends'],r['keys'],np.log(th));ct[a].update(match(ev,r['intents']))
    for i,(q,st,en) in enumerate(r['intents']):
     if any(x==q and en<=t<=en+8000 for x,t in ev):s[a].add((k,i))
  pairs={}
  for a,b in [('baseline','static'),('baseline','adaptive'),('static','adaptive')]:
   pairs[a+'->'+b]=dict(both=len(s[a]&s[b]),lost=len(s[a]-s[b]),gained=len(s[b]-s[a]),neither=96-len(s[a]|s[b]),false_delta=ct[b]['false']-ct[a]['false'])
  out[str(th)]=dict(events=ct,paired=pairs)
 (P/'paired-aggregate.json').write_text(json.dumps(dict(scope='96 paired intents on identical frozen streams, event counts not natural FAR; no threshold selection',cuts=out),indent=2)+'\n')
if __name__=='__main__':main()
