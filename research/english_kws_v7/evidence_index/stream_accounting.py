"""Event accounting for frozen multiple-query synthetic streams.
Query callbacks are not independent mothers and do not establish natural FA/h.
"""
def summarize_callbacks(by_query, samples):
    if type(samples) is not int or samples <= 0:
        raise ValueError("invalid sample count")
    times = {}
    for query, clocks in by_query.items():
        if any(type(c) is not int or not 0 <= c <= samples for c in clocks):
            raise ValueError("callback outside physical stream")
        if any(a >= b for a,b in zip(clocks,clocks[1:])):
            raise ValueError("non-increasing callback clock")
        for c in clocks:
            times.setdefault(c, []).append(query)
    return dict(samples=samples,query_callbacks=sum(map(len,by_query.values())),
                unique_callback_clocks=len(times),affected_queries=sum(bool(v) for v in by_query.values()),
                simultaneous_clocks=sum(len(v)>1 for v in times.values()))

def consolidate_mothers(rows):
    ids=set();result=dict(mothers=0,samples=0,query_callbacks=0,unique_callback_clocks=0,simultaneous_clocks=0)
    for mother_id,by_query,samples in rows:
        if not mother_id or mother_id in ids:
            raise ValueError("duplicate mother")
        ids.add(mother_id);one=summarize_callbacks(by_query,samples)
        result['mothers']+=1
        for k in ('samples','query_callbacks','unique_callback_clocks','simultaneous_clocks'):result[k]+=one[k]
    if not ids:raise ValueError("empty panel")
    return result
