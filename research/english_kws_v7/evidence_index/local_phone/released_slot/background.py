"""Independent digital background diagnostic, not continuous natural FAR."""
from pathlib import Path
import numpy as np,torch,json,collections
from torch.nn.functional import log_softmax
from train_margin import load_init,extract,J,H,sha
from candidate import Identity,Reject,cube,rejection_features
from outer import scan
from proposal import choose
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment'
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    d=J(P/'candidate-aggregate.json');f=P/'identity-model.pt';f2=P/'rejection-model.pt';assert sha(f)==d['identity_sha'] and sha(f2)==d['rejection_sha'];w=torch.load(f,weights_only=True);r=torch.load(f2,weights_only=True);identity=Identity();identity.load_state_dict(w['model']);reject=Reject();reject.load_state_dict(r['model']);identity.eval();reject.eval()
    C=J(B/'segment-receipt.json')['clips'];qs=sorted({tuple(c['q'])for c in C if c['split']=='exposed_check'});train={tuple(c['q'])for c in C if c['split']=='head_fit'};assert not set(qs)&train
    g=collections.defaultdict(list)
    for q in qs:g[len(q)].append(q)
    m,mu,sd,_=load_init();m.eval();out=[]
    with torch.no_grad():
        for bi,(kind,rms) in enumerate([('silence',0.),('white002',.02),('white008',.08),('white012',.12)]):
            pcm=np.clip(np.rint(np.random.default_rng(137011+bi).normal(size=16000*12)*rms*32768),-32768,32767).astype(np.int16);lp=log_softmax(m.trunk(torch.tensor((extract(pcm)-mu)/sd)[None],return_hidden=True)[0][0],-1).numpy();peak=[];hits=0;cell=0;phaseout=[]
            for phase in (0,2):
                counts=collections.Counter();maxs=[]
                for k,qq in g.items():
                    _,s,d=scan(lp,qq,[k*j for j in (4,6,8,10)]);sel=choose(s,d,None,phase);v,mask=cube(lp,s[sel],d[sel],qq);x=torch.tensor(v);mask=torch.tensor(mask);id,z=identity(x,mask,w['mu'],w['sd']);rej=reject((rejection_features(x,mask,z)-r['mu'])/r['sd']);mx=rej.amax(0)
                    counts['query_n']+=len(qq);counts['release_cells']+=rej.numel();counts['ge0_cells']+=int((rej>=0).sum());counts['ge0_queries']+=int((mx>=0).sum());maxs.extend(mx.tolist())
                phaseout.append(dict(phase=phase,counts=dict(counts),max_reject=float(max(maxs)),median_query_max=float(np.median(maxs))))
            out.append(dict(kind=kind,rms=rms,pcm_sha=H(pcm),seconds=12,phases=phaseout))
    (P/'background-aggregate.json').write_text(json.dumps(dict(scope='independent digital background, 24 held ordinary paths, same release cadence, not natural FAR',result=out),indent=2)+'\n');print(json.dumps(out,indent=2),flush=True)
if __name__=='__main__':main()
