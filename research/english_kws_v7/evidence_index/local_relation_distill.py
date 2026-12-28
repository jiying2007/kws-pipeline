"""Teacher/student relative geometry on exact student-selected acoustic
windows, centered within each utterance. Teacher can be noncausal; no
independent phonetic boundary or target truth is implied."""
import numpy as np
def local_relation(student,teacher,spans,eps=1e-8):
    if len(student)!=len(teacher)or len(student)!=len(spans)or len(student)<2:raise ValueError('bad relation roster')
    def vectors(seq):
        v=[]
        for x,(lo,hi)in zip(seq,spans):
            a=np.asarray(x,dtype=float)
            if a.ndim!=2 or not np.isfinite(a).all()or not 0<=lo<hi<=len(a):raise ValueError('bad local interval')
            v.append(a[lo:hi].mean(0)-a.mean(0))
        z=np.array(v);norm=np.linalg.norm(z,axis=1,keepdims=True);return z/np.maximum(norm,eps),norm
    if any(len(a)!=len(b)for a,b in zip(student,teacher)):raise ValueError('clocks differ')
    u,n=vectors(student);v,_=vectors(teacher);k=len(u);d=u@u.T-v@v.T;np.fill_diagonal(d,0)
    loss=float(np.sum(d*d)/(k*(k-1)));g=4*d@u/(k*(k-1));gz=np.where(n>eps,(g-u*np.sum(g*u,axis=1,keepdims=True))/np.maximum(n,eps),g/eps)
    out=[]
    for a,(lo,hi),h in zip(student,spans,gz):
        z=np.broadcast_to(-h/len(a),np.shape(a)).copy();z[lo:hi]+=h/(hi-lo);out.append(z)
    return loss,out
