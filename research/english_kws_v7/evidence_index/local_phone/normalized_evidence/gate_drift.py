"""Frozen CHECK gate/conditional identity audit, no fitting; compare matched arms.
Outer padding is a label proxy, not a speech detector calibration.
"""
from pathlib import Path
import sys,json,collections,numpy as np,torch
from train_margin import load_init,sha,H,extract,targets,J,INIT
from normalized import shadows
P=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    m,mu,sd,_=load_init();d=J(P/'check/check-manifest.json');f=P/'check/check-audio.npz';assert sha(f)==d['audio_sha'];D=np.load(f)
    A={};meta={}
    for arm in ('baseline','raw','joint','factor'):
        m,_,_,_=load_init()
        if arm!='baseline':
            fp=P/(arm+'-model.pt');r=J(P/(arm+'-fit.json'));assert sha(fp)==r['sha'];m.load_state_dict(torch.load(fp,weights_only=True))
        m.eval();data={}
        with torch.no_grad():
            for r in d['rows']:
                y=D[r['pcm_key']];assert H(y)==r['pcm_sha'];x=(extract(y)-mu)/sd;z,h=m.trunk(torch.tensor(x)[None],return_hidden=True);s=shadows(z,2*torch.tanh(m.residual(h)))
                lp,e=s['raw' if arm=='baseline' else arm];tr=s['trunk'][0][0];gate=tr[...,39].exp().numpy();adjust=None if lp is None else lp[0,...,39].exp().numpy();Y,W=targets(r,len(x));p=W&(Y[:,39]>=.9);v=W&(Y[:,:39].max(1)>=.9)
                row=dict(key=r['pcm_key'],group=r['root']+'|'+r['condition'],pad_count=int(p.sum()),phone_count=int(v.sum()),pad_trunk_sum=float(gate[p].sum()),phone_trunk_sum=float(gate[v].sum()),pad_adjust_sum=None if adjust is None else float(adjust[p].sum()),phone_adjust_sum=None if adjust is None else float(adjust[v].sum()))
                data[row['key']]=row
        A[arm]=data
    groups=collections.defaultdict(dict)
    for arm,data in A.items():
        for group in sorted({r['group']for r in data.values()}):
            rows=[r for r in data.values()if r['group']==group];base=[A['baseline'][r['key']]for r in rows];z={}
            for name in ('pad','phone'):
                n=sum(r[name+'_count']for r in rows);assert n==sum(r[name+'_count']for r in base)
                v=sum(r[name+'_trunk_sum']for r in rows);b=sum(r[name+'_trunk_sum']for r in base)
                w=[r[name+'_adjust_sum']for r in rows]
                z[name]=dict(frames=n,trunk_blank_mean=v/n,baseline_trunk_blank_mean=b/n,trunk_delta=(v-b)/n,adjusted_blank_mean=None if w[0] is None else sum(w)/n)
            groups[arm][group]=z
    (P/'gate-drift-aggregate.json').write_text(json.dumps(dict(scope='same fresh CHECK PCM; outer padding and known phone native label proxies; raw independent residual not normalized probability',groups=groups),indent=2)+'\n')
    print(json.dumps(groups,indent=2),flush=True)
if __name__=='__main__':main()
