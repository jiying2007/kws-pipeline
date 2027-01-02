"""Independent split/voice/root actual waveform forward. Fixed released score and greedy complete sequence."""
from pathlib import Path
import json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax
from train_margin import load_init,J,sha,H,extract,ids,contains
from outer import scan
from proposal import choose,near_mask
P=Path(__file__).resolve().parent
ROOTS=('piper','kitten','flite');ARMS=('frozen','dense','sequence')
def greedy(lp):
    # CTC collapse: consecutive repeats merge; blank resets. Each tuple stores frame start/end.
    out=[];prior=39
    for t,i in enumerate(lp.argmax(1)):
        i=int(i)
        if i!=39:
            if i==prior:out[-1]=(i,out[-1][1],t+1)
            else:out.append((i,t,t+1))
        prior=i
    return out
def edit(a,b):
    p=list(range(len(b)+1))
    for i,u in enumerate(a):
        q=[i+1]
        for j,v in enumerate(b):q.append(min(p[j+1]+1,q[-1]+1,p[j]+(u!=v)))
        p=q
    return p[-1]
def hits(seq,bank):
    q=tuple(v[0]for v in seq);out=[]
    for w in bank:
        for i in range(len(q)-len(w)+1):
            if q[i:i+len(w)]==w:out.append((w,seq[i][1],seq[i+len(w)-1][2]))
    return sorted(out,key=lambda x:(x[2],x[1],x[0]))
def match(events,truth):
    # Match one-to-one only where end/IoU constraint, maximum matching (small bounded graph).
    edges={}
    for i,(w,a,b)in enumerate(events):
        v=[]
        for j,(q,lo,hi)in enumerate(truth):
            if w!=q:continue
            ov=max(0,min(b,hi)-max(a,lo));iou=ov/(b-a+hi-lo-ov)
            if iou>=.5 and abs(b-hi)<=8:v.append(j)
        edges[i]=v
    assigned={}
    def dfs(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in assigned or dfs(assigned[j],seen):assigned[j]=i;return True
        return False
    for i in edges:dfs(i,set())
    return len(assigned),len(events)-len(assigned)
def expected(r):
    q=ids(r['qs'][r['role']]);pre=ids(('M EH1 N SH AH0 N'if r['carrier']==0 else'S P IY1 K').split());post=ids(('W AH1 N S'if r['carrier']==0 else'T AH0 D EY1').split());return q,pre+q+post
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);data={};audio={};sel=J(P/'selection.json');alllex={ids(q)for p in sel['families']for q in p['phones']}
 old=J(P.parent/'v1352_local_phone/manifest.json');alllex.update(ids(q)for r in old['rows']if r['split']=='TRAIN'for q in r['qs'])
 for root in ROOTS:
  d=J(P/root/'check-manifest.json');fp=P/root/'check-audio.npz';assert sha(fp)==d['audio_sha'];z=np.load(fp)
  for r in d['rows']:
   if r['split']=='TRAIN':continue
   k=(root,r['pcm_key']);a=z[r['pcm_key']];assert H(a)==r['pcm_sha'];data[k]=r;audio[k]=a
 out=[];stream=[];cells=0;t=time.monotonic()
 for arm in ARMS:
  m,mu,sd,_=load_init();m=m.trunk.eval()
  if arm!='frozen':
   f=P/(arm+'-model.pt');assert sha(f)==J(P/(arm+'-fit.json'))['sha'];m.load_state_dict(torch.load(f,weights_only=True))
  def infer(y):
   with torch.no_grad():return log_softmax(m(torch.tensor((extract(y)-mu)/sd)[None]),-1)[0].numpy()
  lp={k:infer(y)for k,y in audio.items()}
  for key,r in data.items():
   p=lp[key];q,full=expected(r);f=ids(r['qs'][1-r['role']]);absent=[a for a in sorted(alllex)if len(a)==len(q)and a!=f and not contains(full,a)];assert absent and not contains(full,f)
   seq=greedy(p);pred=tuple(x[0]for x in seq);record=dict(arm=arm,root=r['root'],split=r['split'],condition=r['condition'],qualified=r['qualified'],per_edits=edit(pred,full),per_phones=len(full),word=contains(pred,q),foil=contains(pred,f),near_peak=False,joint=False,sibling=False,coverage=False)
   if r['span'] is not None:
    lo=int(np.ceil((r['span'][0]+r['mark_offset']+640)/160))-1;hi=int(np.ceil((r['span'][1]+r['mark_offset']+640)/160))-1;k=len(q);v,s,d=scan(p,[q,f]+absent,[k*j for j in (4,6,8,10)]);ix=choose(s,d,None,0);v=v[ix];n=near_mask(s[ix],d[ix],lo,hi);b=int(v[:,0].argmax());cells+=v.size
    record.update(near_peak=bool(n[b]),joint=bool(n[b]and v[b,0]>v[:,1:].max()),coverage=bool(n.any()),sibling=bool(n.any()and v[np.flatnonzero(n)[v[n,0].argmax()],0]>v[np.flatnonzero(n)[v[n,0].argmax()],1]))
   out.append(record)
  for split in ('CAL','LOCKED'):
   bank=sorted({ids(q)for r in sel['families']if r['split']==split and r['intent']for q in r['phones']})
   for root in ROOTS:
    for co in ('clean','white5'):
     keys=[k for k,r in data.items()if r['split']==split and r['root']==root and r['condition']==co];rng=np.random.default_rng(1373);keys=[keys[i]for i in rng.permutation(len(keys))]
     wav=[];truth=[];off=0;unknown=0
     for k in keys:
      r=data[k];y=audio[k];pad=(-len(y))%160
      if r['intent']:
       if r['span'] is None:unknown+=1
       else:
        q,_=expected(r);lo=(off+r['span'][0]+r['mark_offset']+640)/160-1;hi=(off+r['span'][1]+r['mark_offset']+640)/160-1;truth.append((q,lo,hi))
      wav.append(np.pad(y,(0,pad)));off+=len(y)+pad
     p=infer(np.concatenate(wav));e=hits(greedy(p),bank);matched,false=match(e,truth);peaks={}
     for length in sorted({len(q)for q in bank}):
      qs=[q for q in bank if len(q)==length];v,s,d=scan(p,qs,[length*j for j in (4,6,8,10)]);ix=choose(s,d,None,0);z=v[ix];ss=s[ix];dd=d[ix];cells+=z.size
      for i,q in enumerate(qs):
       mm=[near_mask(ss,dd,a,b)for w,a,b in truth if w==q];good=np.logical_or.reduce(mm)if mm else np.zeros(len(ix),bool)
       peaks[str(q)]=dict(pos=[float(z[n,i].max())if n.any()else None for n in mm],neg=float(z[~good,i].max())if (~good).any()else None)
     stream.append(dict(arm=arm,split=split,root=root,condition=co,seconds=off/16000,intents=len(truth),unknown=unknown,greedy_events=len(e),greedy_hit=matched,greedy_false=false,peaks=peaks))
  print(arm,len(lp),len(stream),flush=True)
 ag={}
 for arm in ARMS:
  for split in ('CAL','LOCKED'):
   for root in ROOTS:
    for co in ('clean','white5'):
     a=[x for x in out if (x['arm'],x['split'],x['root'],x['condition'])==(arm,split,root,co)];b=[x for x in a if x['qualified']];ag['|'.join((arm,split,root,co))]=dict(n=len(a),qualified=len(b),edits=sum(x['per_edits']for x in b),phones=sum(x['per_phones']for x in b),**{k:sum(x[k]for x in b)for k in ('word','foil','near_peak','joint','sibling','coverage')})
 gates={}
 for arm in ARMS:
  th=max(v['neg']for s in stream if s['arm']==arm and s['split']=='CAL'for v in s['peaks'].values()if v['neg']is not None)
  for s in stream:
   if s['arm']!=arm:continue
   k='|'.join(s[x]for x in ('arm','split','root','condition'));gates[k]={x:v for x,v in s.items()if x not in ('arm','split','root','condition','peaks')};gates[k].update(threshold=th,peak_covered=sum(p is not None and p>th for v in s['peaks'].values()for p in v['pos']),negative_query_streams=sum(v['neg'] is not None and v['neg']>th for v in s['peaks'].values()))
 meta=dict(scope='balanced synthetic CAL/LOCKED families and voices; native proxy; greedy callbacks no product FAR; known-span released peak diagnostic',forwards=len(data)*len(ARMS)+len(stream),cells=cells,seconds=time.monotonic()-t,groups=ag,gates=gates)
 (P/'public-aggregate.json').write_text(json.dumps(meta,indent=2)+'\n');(P/'private-eval.json').write_text(json.dumps(out,separators=(',',':'))+'\n');(P/'private-streams.json').write_text(json.dumps(stream,separators=(',',':'))+'\n')
 for k,v in ag.items():
  if 'LOCKED' in k:print(k,v,flush=True)
 for k,v in gates.items():
  if 'LOCKED' in k:print(k,v,flush=True)
if __name__=='__main__':main()
