"""Reverse only interior hidden-frame order algebraically. Diagnostic feature
intervention, not rendered audio, not a real negative and not a training target."""
from pathlib import Path
import json,collections,numpy as np,torch
from torch.nn import functional as F
from segment_features import Head,feature,prefix
P=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=json.loads((P/'segment-receipt.json').read_text());R=d['rows'];C=d['clips'];D=np.load(P/'segment-cache.npz');X=D['moment'];N=np.array([r['end']-r['start']for r in R],np.float32);Z=X.copy()
    # Mean/variance/endpoints remain unchanged; for fixed endpoints reverse
    # interior time indices, which changes the sign of their contribution.
    Z[:,256:]=(2*(X[:,192:256]-X[:,128:192])/N[:,None])-X[:,256:]
    Z[N<=3]=X[N<=3] # zero/one interior frame => no change
    # Direct check on random features and 1–12 frames.
    h=np.random.default_rng(1367).normal(size=(12,64));err=0.
    for n in range(1,13):
        a=h[:n].copy();b=a.copy();b[1:-1]=a[1:-1][::-1]
        fa=feature(a,prefix(a),0,n,'moment');fb=feature(b,prefix(b),0,n,'moment');z=fa.copy()
        if n>3:z[256:]=2*(z[192:256]-z[128:192])/n-z[256:]
        err=max(err,float(abs(z-fb).max()))
    assert err<1e-6
    pack=torch.load(P/'moment-head.pt',weights_only=True);head=Head();head.load_state_dict(pack['model']);head.eval();x=(Z-pack['mean'].numpy())/pack['std'].numpy()
    with torch.no_grad():out=np.concatenate([F.log_softmax(head(torch.tensor(x[i:i+2048])),-1).numpy()for i in range(0,len(x),2048)])
    base=np.load(P/'moment-pred.npy');A=collections.defaultdict(list)
    for i,r in enumerate(R):
        c=C[r['clip']]
        if c['split']=='head_fit'or not r['critical']or r['jitter']!=0:continue
        k=(c['split'],c['source'],c['condition'],'n<=3'if N[i]<=3 else'n>=4')
        p,f=r['label'],r['foil'];A[k].append((float(base[i,p]-base[i,f]),float(out[i,p]-out[i,f])))
    ret={}
    for k,v in A.items():
        a=np.asarray(v);ret['|'.join(k)]=dict(n=len(a),original_wins=int((a[:,0]>0).sum()),interior_reverse_wins=int((a[:,1]>0).sum()),median_margin_delta=float(np.median(a[:,1]-a[:,0])),flips=int(((a[:,1]>0)!=(a[:,0]>0)).sum()))
    (P/'permutation-aggregate.json').write_text(json.dumps(dict(scope='feature-level intervention only',direct_check_max=err,groups=ret),indent=2)+'\n')
if __name__=='__main__':main()
