"""New voice and carrier with seen lexical family; independent of fit."""
import json,time,hashlib
from pathlib import Path
import numpy as np,torch
from joint import Joint
from train import load,J,sha
from eval import first_run
from features import extract
P=Path(__file__).resolve().parent;C=P.parent/'v1337_known_control'
def main():
    torch.set_num_threads(3);D,_=load();F=J(P/'fit.json');raw=J(C/'board.json');A=np.load(C/'audio.npz')
    assert sha(C/'audio.npz')==raw['archive_sha'];assert not ({r['pcm_sha']for r in D['rows']}&{r['pcm_sha']for r in raw['rows']});assert {r['source']for r in raw['rows']}=={r['source']for r in D['rows']if r['split']=='CHECK'}
    mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);fams=['v1335_juncture|'+str(i)for i in range(6)];labels=[(k,j)for k in fams for j in (0,1)];q=torch.tensor([[D['families'][k]['queries'][j]for k,j in labels]],dtype=torch.float32)
    x=[]
    for r in raw['rows']:
        a=A[r['key']];assert hashlib.sha256(a.tobytes()).hexdigest()==r['pcm_sha'];assert r['body']==D['families'][fams[r['family']]]['words'][r['role']];x.append((extract(a)-mu)/sd)
    out={};details={}
    for arm,fit in F['arms'].items():
        m=Joint().eval();f=P/(arm+'-model.pt');assert sha(f)==fit['model_sha'];m.load_state_dict(torch.load(f,weights_only=True)['state']);rr=[]
        with torch.inference_mode():
            for r,a in zip(raw['rows'],x):
                if arm=='energy_boundary':a=np.repeat(a.mean(1,keepdims=True),40,axis=1)
                z=m(torch.from_numpy(a[None]),q)[0].numpy();cb=[first_run(v[:,0])for v in z];i=labels.index((fams[r['family']],r['role']));sib=labels.index((fams[r['family']],1-r['role']));s,e=r['body_interval']
                avail=[(v,j)for j,v in enumerate(cb)if v is not None];first=min((v for v,j in avail),default=None);firsts=[j for v,j in avail if v==first]
                hit=cb[i]is not None and s<=cb[i]<=e+8000;ok=len(firsts)==1 and firsts[0]==i and s<=first<=e+8000
                rr.append(dict(key=r['key'],condition=r['condition'],hit=hit,first_correct=ok,sibling_false=cb[sib]is not None,unrelated=sum(v is not None for j,v in enumerate(cb)if j not in(i,sib)),any_wrong=any(v is not None for j,v in enumerate(cb)if j!=i),callbacks=cb))
        def stat(v):return dict(clips=len(v),correct_query_hit=sum(r['hit']for r in v),first_correct=sum(r['first_correct']for r in v),sibling_false=sum(r['sibling_false']for r in v),any_wrong=sum(r['any_wrong']for r in v),unrelated_queries=sum(r['unrelated']for r in v))
        out[arm]=dict(all=stat(rr),clean=stat([r for r in rr if r['condition']=='clean']),white5=stat([r for r in rr if r['condition']=='white5']));details[arm]=rr;print(arm,out[arm],flush=True)
    (P/'control-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');(P/'control-receipt.json').write_text(json.dumps(dict(arms=details,fit_sha=sha(P/'fit.json'),board_sha=sha(C/'board.json')),indent=2)+'\n')
if __name__=='__main__':main()
