import numpy as np
def event_score(probs,pos,threshold,r):
    # 120ms fixed support, scored time = center, release latency separately.
    # Event at first run of eligible frame; rearm after >=100ms of inactivity.
    hits=[];last_active=-100000
    for i,(p,t)in enumerate(zip(probs,pos)):
      c=int(np.argmax(p))
      if c<2 and p[c]>=threshold:
        if int(t)-last_active>=1600:hits.append((c,int(t),float(p[c])))
        last_active=int(t)
    correct=[];false=[];mid=sum(r['span'])//2
    for c,t,s in hits:
      if not correct and c==r['role'] and abs(t-960-mid)<=1600:correct.append((c,t,s))
      else:false.append((c,t,s))
    return dict(hit=bool(correct),false=len(false),wrong_role=sum(c!=r['role'] and abs(t-960-mid)<=1600 for c,t,s in false),events=hits,latency=None if not correct else (correct[0][1]-mid)/16)
def measure(rows,post,th,part,cond=None,root=None,position=None,subset=None):
    rr=[r for r in rows if r['part']==part and (cond is None or cond==r['condition'])and(root is None or root==r['root'])and(position is None or position==r['position'])and(subset is None or r['key']in subset)]
    a=[event_score(*post[r['key']],th,r)for r in rr];exposure=sum((int(post[r['key']][1][-1])-int(post[r['key']][1][0])+1920)/16000 for r in rr)
    return dict(n=len(a),hit=sum(t['hit']for t in a),false=sum(t['false']for t in a),wrong_role=sum(t['wrong_role']for t in a),role=[dict(n=sum(r['role']==i for r in rr),hit=sum(t['hit']and r['role']==i for t,r in zip(a,rr)))for i in (0,1)],exposure_seconds=exposure,latency_ms=[t['latency']for t in a if t['hit']])
def select(rows,post,subset=None):
    candidates=[]
    for th in [.50,.60,.70,.80,.90,.95,.975,.99,.995,.999,1.01]:
      m=measure(rows,post,th,'cal',subset=subset)
      candidates.append((th,m))
    # No more than 1 false per 16 CAL clips; selection favors worst-role recall, then total recall.
    eligible=[(th,m)for th,m in candidates if m['false']<=m['n']//16]
    return max(eligible,key=lambda q:(min(r['hit']/max(1,r['n'])for r in q[1]['role']),q[1]['hit'],-q[1]['false'],-q[0])),candidates
