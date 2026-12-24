"""Source-preserving, equal-presentation schedule for nested training subsets."""
from collections import defaultdict,deque
import random

def remap_batches(batches, source_by_id, subset, *, seed):
    """Map each source slot to a subset item, cycling shuffled per-source pools.

    No item repeats within a batch; per-source cycles exhaust all candidates
    before reuse, except a queued candidate may be deferred within a batch.
    """
    subset=list(subset)
    if len(set(subset))!=len(subset) or not subset:raise ValueError("distinct nonempty subset required")
    pools=defaultdict(list)
    for i in subset:
        if i not in source_by_id:raise ValueError("unknown subset item")
        pools[source_by_id[i]].append(i)
    rng=random.Random(seed);queues={s:deque() for s in pools}
    result=[]
    for batch in batches:
        batch=list(batch);out=[];used=set()
        for i in batch:
            if i not in source_by_id:raise ValueError("unknown schedule item")
            s=source_by_id[i]
            if s not in pools:raise ValueError("missing source in subset")
            q=queues[s]
            if not any(j not in used for j in q):
                if q:
                    remaining=[j for j in pools[s] if j not in q]
                    if not any(j not in used for j in remaining):raise ValueError("batch exceeds distinct source pool")
                    rng.shuffle(remaining);q.extend(remaining)
                else:
                    r=pools[s].copy();rng.shuffle(r);q.extend(r)
            for _ in range(len(q)):
                j=q.popleft()
                if j not in used:break
                q.append(j)
            else:raise ValueError("batch exceeds distinct source pool")
            out.append(j);used.add(j)
        result.append(out)
    return result
