"""Frozen-feature relative contrast and single-clip prototype diagnostics.

This is weak-intent research arithmetic; neither source admission nor KWS.
"""
from __future__ import annotations
import math
import numpy as np

REGIONS = ("full", "first", "mid", "last")


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected finite nonempty vector")
    return x / max(float(np.linalg.norm(x)), 1e-12)


def frameunit(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("expected finite feature matrix")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def region(x, label):
    if label not in REGIONS:
        raise ValueError("unknown region")
    y = x if label == "full" else np.array_split(x, 3)[REGIONS.index(label)-1]
    if not len(y):
        raise ValueError("empty region")
    return y


def dtw_path(x, y):
    """Minimum sum cosine-cost path with deterministic length and step ties."""
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or y.ndim != 2 or not len(x) or not len(y) or x.shape[1] != y.shape[1]:
        raise ValueError("incompatible DTW inputs")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite DTW inputs")
    d = np.maximum(1-x@y.T, 0)
    n, m = d.shape
    c = np.full((n+1, m+1), np.inf)
    l = np.zeros((n+1, m+1), np.int32)
    back = np.zeros((n+1, m+1), np.uint8)
    c[0, 0] = 0
    for i in range(1, n+1):
        for j in range(1, m+1):
            v, z, k = min((c[i-1, j-1], l[i-1, j-1], 0),
                          (c[i-1, j], l[i-1, j], 1),
                          (c[i, j-1], l[i, j-1], 2))
            c[i, j] = v+d[i-1, j-1]; l[i, j] = z+1; back[i, j] = k
    i, j = n, m; a, b = [], []
    while i > 0 and j > 0:
        a.append(i-1); b.append(j-1); k = back[i, j]
        if k != 2:
            i -= 1
        if k != 1:
            j -= 1
    if i != 0 or j != 0 or len(a) != l[n, m]:
        raise ValueError("incomplete DTW path")
    return np.array(a[::-1]), np.array(b[::-1])


def paired_direction(pos, neg, label, method):
    """Oriented matched-pair difference. Both clips are needed; not a detector."""
    x, y = region(frameunit(pos), label), region(frameunit(neg), label)
    if x.shape[1] != y.shape[1]:
        raise ValueError("incompatible representation dimensions")
    if method == "mean":
        return unit(x.mean(0)-y.mean(0))
    if method == "aligned":
        i, j = dtw_path(x, y)
        return unit((x[i]-y[j]).mean(0))
    raise ValueError("unknown contrast method")


def equal_source_direction(source_vectors):
    """Equal source weights after per-source normalized mean; reject imbalance by caller."""
    if not source_vectors or any(not len(v) for v in source_vectors):
        raise ValueError("missing source vectors")
    return unit(np.mean([unit(np.mean(v, axis=0)) for v in source_vectors], axis=0))


def single_window(x, label, form):
    """Single-clip pooled frame feature; center only within the same clip."""
    x = frameunit(x)
    local = region(x, label).mean(0)
    if form == "plain":
        return unit(local)
    if form == "local-minus-full" and label != "full":
        return unit(local-x.mean(0))
    raise ValueError("invalid single-clip feature form")


def fit_midpoint(source_pairs):
    """Equal-source oriented prototype and midpoint; no threshold search.

    Each source provides an equal roster of (positive, negative) intent pairs.
    The fit cannot establish phonetic truth of those weak labels.
    """
    if not source_pairs or any(not len(s) for s in source_pairs):
        raise ValueError("missing source pairs")
    pos = [np.mean([x for x, _ in s], axis=0) for s in source_pairs]
    neg = [np.mean([y for _, y in s], axis=0) for s in source_pairs]
    w = unit(np.mean([a-b for a,b in zip(pos,neg)],axis=0))
    if not np.any(w):
        raise ValueError("unidentifiable direction")
    threshold = float(np.mean([(a@w+b@w)/2 for a,b in zip(pos,neg)]))
    if not math.isfinite(threshold):
        raise ValueError("invalid midpoint")
    return w, threshold


def signed_margin(feature, w, threshold):
    value = float(np.asarray(feature)@w-threshold)
    if not math.isfinite(value):
        raise ValueError("nonfinite margin")
    return value


def remove_nuisance(direction, offsets, *, relative_tol=1e-8):
    """Orthogonal projection out of known training-only nuisance mean span."""
    w = unit(direction)
    offsets = np.asarray(offsets, dtype=np.float64)
    if offsets.ndim != 2 or offsets.shape[1] != len(w) or not np.isfinite(offsets).all():
        raise ValueError("invalid nuisance offsets")
    if not len(offsets) or not np.any(offsets):
        return w, 0
    _, singular, vt = np.linalg.svd(offsets, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * relative_tol))
    basis = vt[:rank]
    residual = w - basis.T @ (basis @ w)
    if np.linalg.norm(residual) <= 1e-10:
        raise ValueError("unidentifiable direction")
    return unit(residual), rank


def early_anchor(x):
    """Late-two-thirds feature minus first-third proxy (not true phone boundary)."""
    x = frameunit(x)
    a, b, c = np.array_split(x, 3)
    if min(len(a), len(b), len(c)) < 1:
        raise ValueError("empty anchor window")
    return unit(np.concatenate([b, c], axis=0).mean(0)-a.mean(0))


def renderer_midpoint(direction, lexical_groups):
    """Intercept only from target-free, balanced ordinary lexical pair centers.

    Every lexical group has equal weight, regardless of repeats or voice count.
    The caller must ensure the groups contain no target or holdout labels.
    """
    w = unit(direction)
    if not np.any(w) or not lexical_groups or any(not len(g) for g in lexical_groups):
        raise ValueError("missing direction or lexical anchors")
    means = []
    for group in lexical_groups:
        centers = []
        for a, b in group:
            a, b = np.asarray(a), np.asarray(b)
            if a.shape != w.shape or b.shape != w.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError("invalid lexical anchor")
            centers.append(float((a+b)@w/2))
        means.append(float(np.mean(centers)))
    return float(np.mean(means))
