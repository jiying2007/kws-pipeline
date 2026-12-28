"""Label-free, source-balanced spherical acoustic units and CTC target utilities.

No audio/model execution. Fit only on explicit feature/renderer roster. The
units are anonymous clusters, not phone or word labels.
"""
from __future__ import annotations
import numpy as np


def normalize_rows(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=2 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError("expected finite feature matrix")
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def balanced_frames(arrays, sources):
    if len(arrays)!=len(sources) or not arrays:
        raise ValueError("missing or mismatched roster")
    z=[normalize_rows(x) for x in arrays]
    if len({x.shape[1] for x in z})!=1:
        raise ValueError("mismatched feature widths")
    counts={s:sources.count(s) for s in set(sources)}
    w=np.concatenate([np.full(len(x),1/(len(counts)*counts[s]*len(x)),np.float64)
                      for x,s in zip(z,sources)])
    return np.concatenate(z),w/w.sum()


def fit_spherical(x, weights, k, seed, iterations):
    """Weighted k-means++ and exact-count Lloyd iterations, cosine geometry."""
    x=normalize_rows(x);w=np.asarray(weights,dtype=np.float64)
    if w.shape!=(len(x),) or np.any(w<=0) or not np.isfinite(w).all() or not isinstance(k,int) or not 1<k<=len(x) or iterations<1:
        raise ValueError("invalid clustering parameters")
    w=w/w.sum();rng=np.random.default_rng(seed)
    first=int(rng.choice(len(x),p=w));cent=[x[first].copy()]
    nearest=np.maximum(1-x@cent[0],0)
    for _ in range(1,k):
        p=nearest.astype(np.float64)*w
        if p.sum()<=1e-14:raise ValueError("insufficient distinct centroids")
        idx=int(rng.choice(len(x),p=p/p.sum()));cent.append(x[idx].copy())
        nearest=np.minimum(nearest,np.maximum(1-x@cent[-1],0))
    c=normalize_rows(np.stack(cent))
    for _ in range(iterations):
        sim=x@c.T;y=sim.argmax(1);new=[];residual=np.maximum(1-sim[np.arange(len(x)),y],0).astype(np.float64)*w
        for j in range(k):
            ix=y==j
            if np.any(ix):
                v=np.sum(x[ix]*w[ix,None],axis=0).astype(np.float32)
                if np.linalg.norm(v)>1e-12:new.append(v);continue
            i=int(residual.argmax());new.append(x[i]);residual[i]=-1
        c=normalize_rows(np.stack(new))
    return c


def assign(x, centroids):
    x=normalize_rows(x);c=normalize_rows(centroids)
    if x.shape[1]!=c.shape[1]:raise ValueError("feature width mismatch")
    return np.argmax(x@c.T,axis=1).astype(np.int64)


def collapse(units):
    """Collapse adjacent equal code IDs; shift by one (0 is CTC blank only)."""
    u=np.asarray(units)
    if u.ndim!=1 or len(u)==0 or u.dtype.kind not in "iu" or np.any(u<0):
        raise ValueError("invalid unit sequence")
    return (u[np.r_[True,u[1:]!=u[:-1]]]+1).astype(np.int64)


def edit_ratio(a,b):
    a,b=list(a),list(b)
    if not a or not b:raise ValueError("empty unit sequence")
    v=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row=[i]
        for j,y in enumerate(b,1):
            row.append(min(v[j]+1,row[-1]+1,v[j-1]+int(x!=y)))
        v=row
    return float(v[-1]/max(len(a),len(b)))


def histogram(units,k):
    u=np.asarray(units)
    if not isinstance(k,int) or k<1 or u.ndim!=1 or not len(u) or u.dtype.kind not in 'iu' or np.any(u<0) or np.any(u>=k):
        raise ValueError("invalid unit histogram")
    z=np.bincount(u,minlength=k).astype(np.float64)
    return z/z.sum()


def ctc_feasible(tokens,input_length):
    t=np.asarray(tokens)
    if t.ndim!=1 or not len(t) or t.dtype.kind not in 'iu' or np.any(t<=0) or type(input_length) is not int:
        raise ValueError("invalid CTC target")
    return len(t)+int(np.sum(t[1:]==t[:-1]))<=input_length


def nearest_teacher_frames(teacher_ids,student_length):
    """Explicit 16 kHz center-time mapping for the stated 10/20 ms frontends.

    Teacher receptive field 400 with 40 left pad -> center 159.5; student
    window 400 with 240 left pad -> center -40.5. Doubled sample-time math
    avoids float ambiguity. Unmatched boundary or padding is not a label.
    """
    t=np.asarray(teacher_ids)
    if t.ndim!=1 or not len(t) or t.dtype.kind not in 'iu' or np.any(t<=0) or type(student_length) is not int or student_length<1:
        raise ValueError("invalid frame map")
    i=np.arange(student_length,dtype=np.int64)
    student2=320*i-81
    nearest=np.floor_divide(student2-319+320,640)
    valid=(nearest>=0)&(nearest<len(t))&(np.abs(student2-(640*nearest+319))<=320)
    return i[valid],t[nearest[valid]]


def parallel_canonical(arrays):
    """Equal-weight frame mean from same-content feature sequences.

    Choose the median-duration sequence as reference, align the others by
    frozen cosine DTW, and average each aligned reference frame once per source.
    Returns canonical sequence, source-aligned matrices and reference index.
    Caller supplies same-content evidence; alignment itself does not validate it.
    """
    from contrast import dtw_path
    if len(arrays)<2:raise ValueError("need parallel features")
    z=[normalize_rows(a) for a in arrays]
    if len({a.shape[1] for a in z})!=1:raise ValueError("mismatched parallel feature widths")
    ref=sorted(range(len(z)),key=lambda i:(len(z[i]),i))[len(z)//2]
    anchor=z[ref];out=[];lengths=[]
    for i,a in enumerate(z):
        if i==ref:
            out.append(anchor);lengths.append(len(anchor));continue
        x,y=dtw_path(anchor.astype(np.float64),a.astype(np.float64))
        aligned=np.zeros_like(anchor);counts=np.zeros(len(anchor),dtype=np.int64)
        np.add.at(aligned,x,a[y]);np.add.at(counts,x,1)
        if np.any(counts==0):raise ValueError("alignment left uncovered frame")
        aligned/=counts[:,None]
        out.append(aligned);lengths.append(len(x))
    mean=np.mean(np.stack(out),axis=0)
    return mean,out,ref,lengths


def nuisance_basis(alignments,rank):
    """Frame-level parallel residual PCA, equal phrase/source weight."""
    if not alignments or not isinstance(rank,int) or rank<1:raise ValueError("invalid nuisance roster")
    cov=None
    for canonical,aligned in alignments:
        canon=np.asarray(canonical,dtype=np.float64);a=np.asarray(aligned,dtype=np.float64)
        if a.ndim!=3 or canon.shape!=a.shape[1:] or not np.isfinite(a).all() or not np.isfinite(canon).all():
            raise ValueError("invalid aligned frame matrices")
        d=(a-canon[None,:,:]).reshape(-1,canon.shape[-1])
        v=(d.T@d)/len(d)
        cov=v if cov is None else cov+v
    cov/=len(alignments)
    if rank>cov.shape[0]:raise ValueError("invalid nuisance rank")
    evals,evecs=np.linalg.eigh(cov)
    return evecs[:,-rank:].T.astype(np.float32),evals


def project_features(x,basis):
    x=normalize_rows(x);v=np.asarray(basis,dtype=np.float32)
    if v.ndim!=2 or v.shape[1]!=x.shape[1] or not np.isfinite(v).all() or not np.allclose(v@v.T,np.eye(len(v)),atol=1e-4):
        raise ValueError("invalid orthogonal basis")
    return normalize_rows(x-(x@v.T)@v)


def fixed_hubert_l9_centers(raw):
    """Extract the exact official L9 km500 float array without unpickling.

    Accepts only the registered immutable public release bytes; no pickle
    execution, no object deserialization, no support for arbitrary joblib.
    """
    import hashlib
    if not isinstance(raw,bytes) or len(raw)!=1538738 or hashlib.sha256(raw).hexdigest()!="4450dcbc90aa7d0553306a4b0fafef35c9b3c840468f02969273dfbb9db89a23":
        raise ValueError("unregistered quantizer bytes")
    start=634;end=start+500*768*4
    if raw[434:452]!=b"\x8c\x10cluster_centers_" or b"_counts" not in raw[end:end+40]:
        raise ValueError("quantizer layout mismatch")
    x=np.frombuffer(raw,dtype="<f4",count=500*768,offset=start).reshape(500,768).copy()
    if not np.isfinite(x).all():raise ValueError("nonfinite quantizer centers")
    return x


def euclidean_assign(features,centroids):
    """Unnormalized squared-Euclidean assignment for external K-means centroids."""
    x=np.asarray(features,dtype=np.float32);c=np.asarray(centroids,dtype=np.float32)
    if x.ndim!=2 or c.ndim!=2 or not len(x) or not len(c) or x.shape[1]!=c.shape[1] or not np.isfinite(x).all() or not np.isfinite(c).all():
        raise ValueError("invalid Euclidean codebook")
    return np.argmin(np.sum(c*c,axis=1)[None,:]-2*x@c.T,axis=1).astype(np.int64)


def rank_posteriors(scores,k=4):
    """Fixed rank weights; higher score better; no fit or temperature tuning."""
    a=np.asarray(scores)
    if a.ndim!=2 or not len(a) or not np.isfinite(a).all() or type(k) is not int or not 1<=k<=a.shape[1]:
        raise ValueError("invalid rank scores")
    top=np.argsort(-a,axis=1,kind='stable')[:,:k]
    p=np.zeros_like(a,dtype=np.float32)
    weights=np.arange(k,0,-1,dtype=np.float32);weights/=weights.sum()
    np.put_along_axis(p,top,np.broadcast_to(weights,top.shape),axis=1)
    return p
