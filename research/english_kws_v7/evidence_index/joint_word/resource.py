"""Analytic MAC/state bound + host Torch whole-block timing (not SSC305)."""
import json,time
from pathlib import Path
import numpy as np,torch
from joint import Joint,DIM
from train import sha,J,load
P=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);D,X=load();F=J(P/'fit.json');r=next(r for r in D['rows']if r['split']=='CHECK');q=torch.tensor([D['families'][r['family']]['queries']],dtype=torch.float32);x=torch.from_numpy(X[r['key']][:100][None]);assert x.shape==(1,100,40);out={}
    for arm,v in F['arms'].items():
        m=Joint().eval();f=P/(arm+'-model.pt');assert sha(f)==v['model_sha'];m.load_state_dict(torch.load(f,weights_only=True)['state'])
        a=x.mean(-1,keepdim=True).expand_as(x).contiguous()if arm=='energy_boundary'else x
        with torch.inference_mode():
            for _ in range(10):m(a,q)
            t=[]
            for _ in range(50):
                s=time.perf_counter_ns();m(a,q);t.append((time.perf_counter_ns()-s)/1e6)
        out[arm]=dict(params=sum(p.numel()for p in m.parameters()),fp32_parameter_bytes=sum(p.numel()*p.element_size()for p in m.parameters()),host_ms_per_audio_second_median=float(np.median(t)),host_ms_p95=float(np.quantile(t,.95)),measurements=len(t),acoustic_mac_per_frame=40*48+6*(3*48+48*48),query_mac_per_frame=3*48*48+48*6,query_setup_mac=DIM*48+48*48,acoustic_history_fp32_bytes=4*48*2*sum((1,2,4,8,16,32)),scope='Torch batch 100 frames and two queries, single host thread, possible contention; no C front-end, no allocated runtime, no SSC305.')
    (P/'resource-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
