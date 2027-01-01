"""Actual causal full scan for correct, sibling and deterministic unrelated queries."""
import json,hashlib,time
from pathlib import Path
import numpy as np,torch
from joint import Joint,state
from train import load,sha,J
P=Path(__file__).resolve().parent
def first_run(x,n=3):
    count=0
    for i,v in enumerate(x):
        count=count+1 if v>=0 else 0
        if count==n:return (i+1)*160
    return None
def summarize(rows):
    return dict(clips=len(rows),hits=sum(r['hit']for r in rows),miss=sum(r['callback'][0]is None for r in rows),wrong_time=sum(r['callback'][0]is not None and not r['hit']for r in rows),sibling_false=sum(r['callback'][1]is not None for r in rows),unrelated_false=sum(r['callback'][2]is not None for r in rows),strict_success=sum(r['hit']and r['callback'][1]is None and r['callback'][2]is None for r in rows),boundary_proxy_correct=sum(r['aux_correct']for r in rows))
def main():
    torch.set_num_threads(3);D,X=load();F=J(P/'fit.json');assert F['manifest_sha']==sha(P/'manifest.json') and F['protocol_sha']==sha(P/'protocol.json');out={};allrows={}
    rows=[r for r in D['rows']if r['split']=='CHECK'];families=sorted(k for k,v in D['families'].items()if v['split']=='CHECK')
    for arm,fit in F['arms'].items():
        m=Joint().eval();f=P/(arm+'-model.pt');assert sha(f)==fit['model_sha'];m.load_state_dict(torch.load(f,weights_only=True)['state']);rr=[];t0=time.monotonic();max_prefix_err=0
        with torch.inference_mode():
            for i,r in enumerate(rows):
                f=D['families'][r['family']];wrong=families[(families.index(r['family'])+1)%len(families)];q=torch.tensor([[f['queries'][r['role']],f['queries'][1-r['role']],D['families'][wrong]['queries'][r['role']]]],dtype=torch.float32);x=X[r['key']]
                if arm=='energy_boundary':x=np.repeat(x.mean(1,keepdims=True),40,axis=1)
                z=m(torch.from_numpy(x[None]),q)[0].numpy();cb=[first_run(v[:,0]) for v in z];s,e=r['span'];release=min(len(x)-1,(e+2880+159)//160-1)
                # Audit both query roles for same auxiliary boundary.
                a=z[:2,release,1:].argmax(-1);target=state(r['role'],r['onset'],r['ambiguous'])
                if i%12==0:
                    n=max(1,release+1);p=m(torch.from_numpy(x[None,:n]),q)[0].numpy();max_prefix_err=max(max_prefix_err,float(np.max(abs(p-z[:,:n]))));assert np.array_equal(p[:,:,0]>=0,z[:,:n,0]>=0)
                rr.append(dict(key=r['key'],condition=r['condition'],root=r['root'],role=r['role'],onset=r['onset'],ambiguous=r['ambiguous'],callback=cb,hit=cb[0]is not None and s<=cb[0]<=e+8000,aux_correct=bool((a==target).all()),aux=a.tolist(),family=r['family']))
        assert max_prefix_err<1e-4
        out[arm]=dict(all=summarize(rr),clean=summarize([r for r in rr if r['condition']=='clean']),white5=summarize([r for r in rr if r['condition']=='white5']),resolved=summarize([r for r in rr if not r['ambiguous']]),repeat=summarize([r for r in rr if r['ambiguous']]),prefix_max_err=max_prefix_err,query_scans=len(rr)*3,host_elapsed_seconds=time.monotonic()-t0);allrows[arm]=rr
        print(arm,out[arm],flush=True)
    (P/'eval-receipt.json').write_text(json.dumps(dict(arms=allrows,fit_sha=sha(P/'fit.json')),indent=2)+'\n');(P/'aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
