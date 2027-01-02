"""Threshold-free CHECK nominal-body ranking, not operating point or event FAR."""
from pathlib import Path
import json,collections,numpy as np
P=Path(__file__).resolve().parent
def auc(pos,neg):
    a=np.asarray(pos);b=np.asarray(neg);d=a[:,None]-b[None,:]
    return float(((d>0)+.5*(d==0)).mean())
def main():
    outputs={}
    for arm in ('baseline','raw','joint','factor'):
        r=json.loads((P/(arm+'-receipt.json')).read_text());g=collections.defaultdict(list)
        for x in r['body']:g[x['root']+'|'+x['condition']].append(x)
        outputs[arm]={}
        for k,rs in g.items():
            p=np.array([x['score']for x in rs]);f=np.array([x['foil']for x in rs]);o=np.array([x['other']for x in rs]);n=np.maximum(f,o)
            outputs[arm][k]=dict(rows=len(p),paired_winner=int((p>n).sum()),paired_sibling=int((p>f).sum()),median_margin=float(np.median(p-n)),auc_max=auc(p,n),auc_foil=auc(p,f),auc_other=auc(p,o))
    (P/'rank-aggregate.json').write_text(json.dumps(dict(scope='nominal endpoint interval CHECK, all expected and competitor scores; no threshold fit and not event FAR',arms=outputs),indent=2)+'\n');print(json.dumps(outputs,indent=2))
if __name__=='__main__':main()
