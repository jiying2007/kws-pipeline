"""Family-cluster paired bootstrap of reciprocal both-role improvement.
Diagnostic uncertainty, not prospective product confidence."""
from pathlib import Path
import json,collections,numpy as np
P=Path(__file__).resolve().parent
def main():
    D=json.loads((P/'segment-receipt.json').read_text());R=D['rows'];C=D['clips'];pred={'trunk':np.load(P/'segment-cache.npz')['trunk']}
    for m in ('zero','max','moment'):pred[m]=np.load(P/(m+'-pred.npy'))
    A=collections.defaultdict(dict)
    for c in C:
        if c['split']=='head_fit':continue
        w=tuple(sorted((tuple(c['q']),tuple(c['foil']))))
        for j,ix in c['jitter'].items():
            t=[t for t in ix if t>=0 and R[t]['critical']]
            if not t:continue
            r=R[t[0]];g=(c['split'],c['source'],c['condition'],j);key=(g,w,c['pair']);A[key][c['role']]=[float(v[t[0],r['label']]-v[t[0],r['foil']])for v in pred.values()]
    # Merge word-pair clusters with any shared path, matching fitted split geometry.
    words=sorted({w for (g,w,p) in A});parent={q:q for w in words for q in w}
    def find(q):
        while parent[q]!=q:parent[q]=parent[parent[q]];q=parent[q]
        return q
    for a,b in words:
        x,y=find(a),find(b)
        if x!=y:parent[max(x,y)]=min(x,y)
    X=collections.defaultdict(lambda:collections.defaultdict(list))
    for (g,w,p),v in A.items():
        if set(v)!={0,1}:continue
        a=np.array(v[0]);b=np.array(v[1]);X[g][find(w[0])].append(((a>0)&(b>0)).astype(np.int16))
    out={};rng=np.random.default_rng(1367)
    for g,C0 in X.items():
        v=[np.stack(a)for a in C0.values()];s=np.stack([a.sum(0)for a in v]);n=np.array([len(a)for a in v]);indices=rng.integers(0,len(n),size=(2000,len(n)));tot=s[indices].sum(1)/n[indices].sum(1)[:,None]
        result=dict(clusters=len(n),pairs=int(n.sum()),wins=s.sum(0).tolist(),order=list(pred))
        for m in ('trunk','zero','max'):
            delta=tot[:,3]-tot[:,list(pred).index(m)];result['moment_minus_'+m]=dict(delta=float((s.sum(0)[3]-s.sum(0)[list(pred).index(m)])/n.sum()),interval_2_5_97_5=np.percentile(delta,[2.5,97.5]).tolist())
        out['|'.join(g)]=result
    (P/'bootstrap-aggregate.json').write_text(json.dumps(dict(scope='2000 family-cluster paired resamples; diagnostic only',groups=out),indent=2)+'\n')
if __name__=='__main__':main()
