from pathlib import Path
import json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax
from train_margin import load_init,J,sha,H,extract,ids,contains
from conditioning import features,widen
from outer import scan
from proposal import choose,near_mask
P=Path(__file__).resolve().parent;Q=P/'check'
ARMS=('frozen','control','conditioned','consistency')
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    D=J(Q/'check-manifest.json');A=np.load(Q/'check-audio.npz');assert sha(Q/'check-audio.npz')==D['audio_sha']
    rows=D['rows'];lookup={(r['pair'],r['condition'],r['role']):i for i,r in enumerate(rows)}
    template,mu,sd,_=load_init()
    lex={tuple(ids(q)) for r in rows for q in r['qs']}
    # Pre-output fix: fresh board has some unique phone lengths. Include existing TRAIN lexical paths.
    train=J(P.parent/'v1352_local_phone/manifest.json');lex.update(tuple(ids(q)) for r in train['rows'] if r['split']=='TRAIN' for q in r['qs'])
    plans=[]
    for i,r in enumerate(rows):
        q=ids(r['qs'][r['role']]);foil=ids(r['qs'][1-r['role']]);c=r['carrier'];pre=ids(('S T EY1 T' if c==0 else 'AH1 T ER0').split());post=ids(('S L OW1 L IY0' if c==0 else 'AH0 L AW1 D').split());full=pre+q+post
        absent=[v for v in sorted(lex) if len(v)==len(q) and v!=foil and not contains(full,v)]
        assert absent and not contains(full,foil)
        other=next(j for j,s in enumerate(rows)if s['condition']==r['condition']and s['root']==r['root']and s['voice']==r['voice']and s['carrier']==c and s['family']!=r['family']and not contains(pre+ids(s['qs'][s['role']])+post,q))
        plans.append((q,foil,absent,other))
    out=[];streams=[];cells=0;start=time.monotonic()
    for arm in ARMS:
        m,mu,sd,_=load_init();m=m.trunk
        if arm!='frozen':
            m=widen(m);fp=P/(arm+'-model.pt');assert sha(fp)==J(P/(arm+'-fit.json'))['sha'];m.load_state_dict(torch.load(fp,weights_only=True))
        m.eval();lp={};xarr={}
        def infer(y):
            x=features(extract(y),mu,sd,arm in ('conditioned','consistency'))
            if arm=='frozen':x=x[:,:40]
            with torch.no_grad():return log_softmax(m(torch.tensor(x)[None]),-1)[0].numpy()
        for i,r in enumerate(rows):
            y=A[r['pcm_key']];assert H(y)==r['pcm_sha'];xarr[i]=y;lp[i]=infer(y)
        for i,r in enumerate(rows):
            q,foil,absent,j=plans[i];p=lp[i];lo=int(np.ceil((r['span'][0]+r['mark_offset']+640)/160))-1;hi=int(np.ceil((r['span'][1]+r['mark_offset']+640)/160))-1
            if not 0<=lo<hi<=len(p):continue
            k=len(q);v,s,d=scan(p,[q,foil]+absent,[k*j0 for j0 in (4,6,8,10)]);v1,s1,d1=scan(lp[j],[q],[k*j0 for j0 in (4,6,8,10)])
            for phase in (0,2):
                sel=choose(s,d,None,phase);sel1=choose(s1,d1,None,phase);z=v[sel];n=near_mask(s[sel],d[sel],lo,hi);b=int(z[:,0].argmax());near=float(z[n,0].max())if n.any()else None
                cells+=z.size+len(sel1)
                rec=dict(i=i,phase=phase,arm=arm,root=r['root'],condition=r['condition'],qualified=r['qualified'],near_peak=bool(n[b]),joint=bool(n[b] and z[b,0]>z[:,1:].max()),coverage=bool(n.any()),sibling=bool(n.any() and z[np.flatnonzero(n)[z[n,0].argmax()],0]>z[np.flatnonzero(n)[z[n,0].argmax()],1]),best=float(z[b,0]),near=near,wrong=float(z[:,1:].max()),negative=float(v1[sel1].max()))
                out.append(rec)
            # native body marked interval local phone diagnostic, actual qualified only
            if r['qualified']:
                good=0;total=0;crit=None
                for j0,(a,b,pid) in enumerate(r['body_marks']):
                    t=(np.arange(len(p))+1)*160-640;mask=(t>=a+r['mark_offset'])&(t<b+r['mark_offset'])
                    if mask.any():
                        s0=p[mask].mean(0);hit=int(s0[:39].argmax())==pid;good+=hit;total+=1
                        if j0==r['critical']:crit=bool(s0[pid]>s0[foil[j0]])
                out[-1].update(local_good=int(good),local_total=total,critical=crit)
        # True continuous stream inference, CAL versus LOCKED lexical families; per root/condition/voice.
        # No reset inside stream, only initial state. Trailing/leading silence retained.
        rng=np.random.default_rng(1372)
        for split,fs in [('CAL',range(6)),('LOCKED',range(6,12))]:
            bank=sorted({ids(q) for r in rows if r['family'] in fs and r['intent'] for q in r['qs']})
            for rt in ('piper','kitten'):
                for co in ('clean','white5'):
                    for voice in (0,1):
                        ix=[i for i,r in enumerate(rows)if r['root']==rt and r['condition']==co and r['voice']==voice and r['family']in fs]
                        ix=list(rng.permutation(ix));offset=0;wav=[];event=[]
                        for i in ix:
                            r=rows[i];y=xarr[i];pad=(-len(y))%160
                            if r['intent'] and r['qualified']:
                                q=ids(r['qs'][r['role']]);lo=(offset+r['span'][0]+r['mark_offset']+640)/160-1;hi=(offset+r['span'][1]+r['mark_offset']+640)/160-1;event.append((q,lo,hi))
                            # unqualified intent excluded from scoring stream? retain but mark separately for diagnostic
                            elif r['intent']:event.append((ids(r['qs'][r['role']]),(offset+r['span'][0]+r['mark_offset']+640)/160-1,(offset+r['span'][1]+r['mark_offset']+640)/160-1))
                            wav.append(np.pad(y,(0,pad)));offset+=len(y)+pad
                        p=infer(np.concatenate(wav));peaks={}
                        for k in sorted({len(q) for q in bank}):
                            qs=[q for q in bank if len(q)==k];v,s,d=scan(p,qs,[k*j for j in (4,6,8,10)]);sel=choose(s,d,None,0);z=v[sel];ss=s[sel];dd=d[sel];cells+=z.size
                            for col,q in enumerate(qs):
                                # each query score per actual release; classify by end & IoU
                                good=np.zeros(len(sel),bool)
                                for qq,lo,hi in event:
                                    if qq==q:good|=near_mask(ss,dd,lo,hi)
                                peaks[str(q)]=dict(pos=[float(z[near_mask(ss,dd,lo,hi),col].max()) if near_mask(ss,dd,lo,hi).any()else None for qq,lo,hi in event if qq==q],neg=float(z[~good,col].max())if (~good).any()else None)
                        streams.append(dict(arm=arm,split=split,root=rt,condition=co,voice=voice,seconds=offset/16000,n_intents=len(event),peaks=peaks))
        print(arm,'forward',len(rows),'stream',len(streams),flush=True)
    ag={}
    for arm in ARMS:
        for rt in ('piper','kitten'):
            for co in ('clean','white5'):
                for phase in (0,2):
                    a=[r for r in out if r['arm']==arm and r['root']==rt and r['condition']==co and r['phase']==phase and r['qualified']];u=np.array([r['best']for r in a]);v=np.array([r['negative']for r in a]);d=u[:,None]-v[None,:];ag['|'.join((arm,rt,co,str(phase)))]=dict(n=len(a),**{k:sum(r[k]for r in a)for k in ('coverage','near_peak','joint','sibling')},unrelated_auc=float(np.mean((d>0)+.5*(d==0))),local_good=sum(r.get('local_good',0)for r in a),local_total=sum(r.get('local_total',0)for r in a),critical_good=sum(bool(r.get('critical'))for r in a),critical_n=sum(r.get('critical')is not None for r in a))
    # Fit no-false-release cutoff on CAL only, by arm, pooled roots/noise. Test fixed threshold on LOCKED.
    # upper-bound on possible event recall; no cooldown/arbitration, count streams with any nonintent above cutoff not FAR.
    gates={}
    for arm in ARMS:
        a=[r for r in streams if r['arm']==arm and r['split']=='CAL'];threshold=max(v['neg']for r in a for v in r['peaks'].values()if v['neg']is not None)
        for split in ('CAL','LOCKED'):
            for rt in ('piper','kitten'):
                for co in ('clean','white5'):
                    z=[r for r in streams if r['arm']==arm and r['split']==split and r['root']==rt and r['condition']==co];gates['|'.join((arm,split,rt,co))]=dict(threshold=threshold,intents=sum(r['n_intents']for r in z),covered=sum(v is not None and v>threshold for r in z for a in r['peaks'].values()for v in a['pos']),negative_query_streams=sum(v['neg'] is not None and v['neg']>threshold for r in z for v in r['peaks'].values()),seconds=sum(r['seconds']for r in z))
    meta=dict(scope='new synthetic board, native proxy, qualification reported; CAL/LOCKED family-disjoint continuous real model forward, peak coverage not callbacks or FAR',arms=ARMS,board_sha=sha(Q/'check-manifest.json'),audio_sha=D['audio_sha'],forwards=len(rows)*len(ARMS)+len(streams),cells=cells,seconds=time.monotonic()-start,groups=ag,gates=gates)
    (P/'public-aggregate.json').write_text(json.dumps(meta,indent=2)+'\n');(P/'private-rows.json').write_text(json.dumps(out,separators=(',',':'))+'\n');(P/'private-streams.json').write_text(json.dumps(streams,separators=(',',':'))+'\n')
    for k,v in ag.items():
        if 'white5' in k:print(k,v,flush=True)
    for k,v in gates.items():
        if 'LOCKED' in k:print(k,v,flush=True)
if __name__=='__main__':main()
