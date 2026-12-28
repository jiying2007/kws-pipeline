"""Minimum unit edit distance between a complete query and a contiguous
subsequence of an observed decoded token sequence. Recognition evidence only:
not forced alignment, verified timestamps, or exact acoustic truth."""
def substring_edit(query,observed):
    q=list(query);o=list(observed)
    if not q:raise ValueError('empty query')
    # Free leading and trailing observed context. Every query deletion still
    # costs one; no partial query accepted as exact.
    prev=[(0,j)for j in range(len(o)+1)]
    for i,x in enumerate(q,1):
        cur=[(i,0)]
        for j,y in enumerate(o,1):
            cand=[(prev[j][0]+1,prev[j][1]),(cur[j-1][0]+1,cur[j-1][1]),(prev[j-1][0]+int(x!=y),prev[j-1][1])]
            cur.append(min(cand,key=lambda a:(a[0],a[1])))
        prev=cur
    cost,start,end=min((v[0],v[1],j)for j,v in enumerate(prev))
    return cost,start,end
