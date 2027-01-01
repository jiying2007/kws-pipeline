"""Post-exposure diagnostic repair readout; same fixed 0/3 threshold."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
from joint import Joint,state
from train import load,J,sha
from eval import first_run,summarize
from features import extract
P=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(3);D,X=load();F=J(P/'hard-fit.json');assert F['baseline_fit_sha']==sha(P/'fit.json');f=P/'hard_window-model.pt';assert sha(f)==F['model_sha'];m=Joint().eval();m.load_state_dict(torch.load(f,weights_only=True)['state'])
    out={};details={}
    for split in ('NEW_EXPOSED','SAME_WORD_CONTROL'):
        if split=='NEW_EXPOSED':
            rows=[r for r in D['rows']if r['split']=='CHECK'];fam=sorted(k for k,v in D['families'].items()if v['split']=='CHECK');xx=[X[r['key']]for r in rows]
        else:
            C=P.parent/'v1337_known_control';raw=J(C/'board.json');A=np.load(C/'audio.npz');assert sha(C/'audio.npz')==raw['archive_sha'];fam=['v1335_juncture|'+str(i)for i in range(6)];rows=[dict(r,family=fam[r['family']],span=r['body_interval'],ambiguous=bool(r['onset']==1 and r['family']<4))for r in raw['rows']];mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);xx=[]
            for r in rows:
                a=A[r['key']];assert hashlib.sha256(a.tobytes()).hexdigest()==r['pcm_sha'];xx.append((extract(a)-mu)/sd)
        labels=[(k,j)for k in fam for j in (0,1)];q=torch.tensor([[D['families'][k]['queries'][j]for k,j in labels]],dtype=torch.float32);rr=[]
        with torch.inference_mode():
            for r,a in zip(rows,xx):
                z=m(torch.from_numpy(a[None]),q)[0].numpy();cb=[first_run(v[:,0])for v in z];i=labels.index((r['family'],r['role']));sib=labels.index((r['family'],1-r['role']));wrong=labels.index((fam[(fam.index(r['family'])+1)%len(fam)],r['role']));s,e=r['span'];t=cb[i];av=[(v,j)for j,v in enumerate(cb)if v is not None];first=min((v for v,j in av),default=None);firsts=[j for v,j in av if v==first];a0=min(len(a)-1,(e+2880+159)//160-1);target=state(r['role'],r['onset'],r['ambiguous'])
                rr.append(dict(key=r['key'],condition=r['condition'],hit=t is not None and s<=t<=e+8000,strict_end_hit=t is not None and e<=t<=e+8000,callback=[t,cb[sib],cb[wrong]],first_correct=len(firsts)==1 and firsts[0]==i and s<=first<=e+8000,any_wrong=any(v is not None for j,v in enumerate(cb)if j!=i),unrelated=sum(v is not None for j,v in enumerate(cb)if j not in(i,sib)),aux_correct=bool((z[[i,sib],a0,1:].argmax(-1)==target).all()),callbacks=cb))
        def stat(v):return dict(**summarize(v),strict_end_hit=sum(r['strict_end_hit']for r in v),first_correct=sum(r['first_correct']for r in v),any_wrong=sum(r['any_wrong']for r in v),unrelated_queries=sum(r['unrelated']for r in v))
        out[split]=dict(all=stat(rr),clean=stat([r for r in rr if r['condition']=='clean']),white5=stat([r for r in rr if r['condition']=='white5']));details[split]=rr;print(split,out[split],flush=True)
    (P/'hard-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');(P/'hard-receipt.json').write_text(json.dumps(dict(arms=details,fit_sha=sha(P/'hard-fit.json')),indent=2)+'\n')
if __name__=='__main__':main()
