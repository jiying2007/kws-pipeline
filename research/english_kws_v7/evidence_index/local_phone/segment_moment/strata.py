"""Post-specified readout of support duration, place, boundary jitter and reciprocal
wins on fixed predictions. No new fitting or threshold search."""
from pathlib import Path
import json,collections,numpy as np
P=Path(__file__).resolve().parent
def main():
    D=json.loads((P/'segment-receipt.json').read_text());R=D['rows'];C=D['clips'];out={}
    for m in ('trunk','zero','max','moment'):
        pred=np.load(P/'segment-cache.npz')['trunk']if m=='trunk'else np.load(P/(m+'-pred.npy'))
        agg=collections.defaultdict(list);pairs=collections.defaultdict(dict);paired_jitter=collections.defaultdict(dict)
        for c in C:
            if c['split']=='head_fit':continue
            for j,ix in c['jitter'].items():
                for t in ix:
                    if t<0 or not R[t]['critical']:continue
                    r=R[t];n=r['end']-r['start'];position='onset'if r['slot']==0 else'final'if r['slot']==len(c['q'])-1 else'medial'
                    d='1-2'if n<=2 else'3-5'if n<=5 else'6+';margin=float(pred[t,r['label']]-pred[t,r['foil']]);group=(c['split'],c['source'],c['condition'],j)
                    for label in ('all','position:'+position,'duration:'+d):
                        k=group+(label,);agg[k].append(margin);pairs[k,c['pair']][c['role']]=margin
                    paired_jitter[group[:3],c['key']][j]=margin
        out[m]={}
        for k,v in agg.items():
            pa=[r for (g,_),r in pairs.items()if g==k and len(r)==2]
            out[m]['|'.join(k)]=dict(rows=len(v),wins=sum(x>0 for x in v),median=float(np.median(v)),pairs=len(pa),both=sum(r[0]>0 and r[1]>0 for r in pa))
        for g in sorted({g for g,k in paired_jitter}):
            aa=[r for (gg,k),r in paired_jitter.items()if gg==g and set(r)=={'0','-1','1'}]
            out[m]['|'.join(g)+'|all_jitter']=dict(common=len(aa),wins_all=sum(all(v>0 for v in r.values())for r in aa),exact_positive=sum(r['0']>0 for r in aa))
    (P/'strata-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
