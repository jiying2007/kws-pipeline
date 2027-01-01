"""All 12 queries, no nominated family at inference; first-event arbitration."""
import json,time
from pathlib import Path
import numpy as np,torch
from joint import Joint
from train import load,J,sha
from eval import first_run
from features import extract
P=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(3);D,X=load();F=J(P/'fit.json');rows=[r for r in D['rows']if r['split']=='CHECK'];families=sorted(k for k,v in D['families'].items()if v['split']=='CHECK');labels=[(k,j)for k in families for j in (0,1)];q=torch.tensor([[D['families'][k]['queries'][j]for k,j in labels]],dtype=torch.float32)
    pcm=np.load(P/'audio.npz');raw=J(P/'board.json');assert sha(P/'audio.npz')==raw['archive_sha'];phys=0
    for r in rows[::6]:
        key=r['key'].split('|',1)[1].replace('|',':');a=pcm[key];f=extract(a);n=max(1,len(f)//2);p=extract(a[:n*160]);assert np.array_equal(p,f[:n]);phys+=1
    out={};details={}
    for arm,fit in F['arms'].items():
        m=Joint().eval();f=P/(arm+'-model.pt');assert sha(f)==fit['model_sha'];m.load_state_dict(torch.load(f,weights_only=True)['state']);rr=[];start=time.monotonic()
        with torch.inference_mode():
            for r in rows:
                a=X[r['key']]
                if arm=='energy_boundary':a=np.repeat(a.mean(1,keepdims=True),40,axis=1)
                z=m(torch.from_numpy(a[None]),q)[0].numpy();cb=[first_run(v[:,0])for v in z];i=labels.index((r['family'],r['role']));sib=labels.index((r['family'],1-r['role']))
                # Don't resolve simultaneous candidates by an arbitrary ID; any tie is unresolved.
                available=[(v,j)for j,v in enumerate(cb)if v is not None];first=min((v for v,j in available),default=None);firsts=[j for v,j in available if v==first];s,e=r['span'];ok=len(firsts)==1 and firsts[0]==i and s<=first<=e+8000
                rr.append(dict(key=r['key'],condition=r['condition'],ambiguous=r['ambiguous'],first=first,firsts=firsts,correct_index=i,sibling_index=sib,hit=ok,any_wrong=any(v is not None for j,v in enumerate(cb)if j!=i),unrelated=sum(v is not None for j,v in enumerate(cb)if j not in(i,sib)),callbacks=cb))
        def stat(v):return dict(clips=len(v),first_correct=sum(r['hit']for r in v),first_unresolved=sum(len(r['firsts'])>1 for r in v),no_event=sum(r['first']is None for r in v),any_wrong=sum(r['any_wrong']for r in v),unrelated_queries=sum(r['unrelated']for r in v),all_queries=len(v)*12)
        out[arm]=dict(all=stat(rr),clean=stat([r for r in rr if r['condition']=='clean']),white5=stat([r for r in rr if r['condition']=='white5']),resolved=stat([r for r in rr if not r['ambiguous']]),repeat=stat([r for r in rr if r['ambiguous']]),elapsed_seconds=time.monotonic()-start);details[arm]=rr;print(arm,out[arm],flush=True)
    (P/'open-aggregate.json').write_text(json.dumps(dict(arms=out,physical_prefix_fbank=phys,query_count=12,scope='All queries on same new held board; first-event arbitration with ties unresolved. No hour-based FAR.'),indent=2)+'\n');(P/'open-receipt.json').write_text(json.dumps(dict(arms=details,labels=labels,fit_sha=sha(P/'fit.json')),indent=2)+'\n')
if __name__=='__main__':main()
